"""The `workflow` toolkit: run, inspect, and control durable Python workflows."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from mindroom.background_tasks import run_blocking_or_compensate, run_blocking_until_complete
from mindroom.budgets.limits import limit_reached
from mindroom.budgets.run_budget import (
    current_run_cost_budget,
    workflow_budget_reporting,
    workflow_budget_stopped,
)
from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.constants import (
    WORKFLOW_SCOPE_RECEIPT_PREFIX,
    RuntimePaths,  # resolved by tool contract introspection
)
from mindroom.custom_tools._model_catalog import format_model_catalog
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    authorize_delegation,
    budget_for_child_admission,
    running_child_id,
    running_child_run,
)
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_STEERING_CHARS,
    MAX_TOTAL_STEERS_PER_TURN,
    find_workflow_steering_channel,
)
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.matrix.event_types import WORKFLOW_ANSWER_EVENT_TYPE
from mindroom.matrix.state import resolve_room_aliases
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import (
    JOB_TURN_RESTRICTIONS_KEY,
    BackgroundOutcome,
    JobSpec,
    ManagedJobToolkit,
    call_job_id,
    is_workflow_node_job,
    workflow_job_standing,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import (
    current_tool_call,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.output_files import active_tool_output_file_request, current_tool_output_file_request
from mindroom.tool_system.runtime_context import (
    DetachedToolRuntime,
    ToolRuntimeContext,
    current_execution_identity,
    tool_runtime_context,
    with_derived_turn_restrictions,
)
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.tool_system.worker_routing import durable_conversation_scope, parse_tool_execution_identity_payload
from mindroom.tools.native_helpers import validate_action_params
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.
from mindroom.workflow_runs.answers import handle_workflow_answer
from mindroom.workflow_runs.limits import (
    WorkflowLimits,
    ceiling,
    duration_seconds,
    receive_workflow_attempt_cost,
    run_usage,
    run_usage_with_breakdown,
    workflow_cost_limit,
)
from mindroom.workflow_runs.models import (
    LIVE_NODE_STATES,
    LIVE_RUN_STATES,
    NESTED_CALLER_OWNER_PREFIX,
    TERMINAL_RUN_STATES,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    display_run_status,
    nested_owner_parent,
)
from mindroom.workflow_runs.nodes import resolve_source
from mindroom.workflow_runs.peers import all_messages, all_state
from mindroom.workflow_runs.replay import calling_node, nested_key, result_digest
from mindroom.workflow_runs.saved import list_saved, save_source
from mindroom.workflow_runs.start import (
    preflight_source,
    reserve_workflow,
    start_workflow_hooks,
    workflow_jobs_enabled,
    workflow_limits,
    workflow_resource_profiles_available,
)
from mindroom.workflow_runs.store import (
    SupersededAttemptError,
    WorkflowRunNotFoundError,
    WorkflowRunStore,
    WorkflowRunStoreError,
    matches_detached_owner,
    open_workflow_run_store,
    owned_run,
    workflow_store_read_errors,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    import nio

    from mindroom.delegation.steering import SteeringChannel, SteeringReceipt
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
Run durable Python. `start` with one of `source`, `path`, or saved `name` (optional `args`, `title`, `description`, `max_concurrent`, `resource_profile`, `max_cost_usd`); `resume` (optional `source`/`path`/`rerun`), `cancel`, or `save` by `run_id`.
`steer` queues an update for a live child turn in this conversation (`run_id`, `node_id` such as `n4`, `message`).

    from mindroom.workflow import agent, foreach, parallel, spawn, shell, tool, PartialFailure
    def main(args):
        try: notes = foreach(args["items"], lambda x: agent(f"Review {x}", agent_name=args.get("agent")))
        except PartialFailure as e: notes = e.ok
        checks = parallel([lambda: agent("Review", title="Review changes"), lambda: shell("pytest").output])
        return spawn("editor", system_prompt="Edit the report").ask(str([notes, checks]))

agent(task, *, agent_name=None, title=None, name=None, model=None, system_prompt=None, schema=None, minimal=False, output_path=None, ...): fresh copy by default; title only labels, name addresses peers. shell(cmd) -> .ok, .exit_code, .output. tool("kit.fn", **kwargs) calls tools. status(text) updates live run progress. Return text or JSON; MindRoom calls main(args). Resume replays Python and reuses saved calls: write via shell/tool/agent; check indeterminate effects before rerun.
Call workflow_read(action="help") for advanced features (peers, shared state, schemas), saved workflows, and available agents and models.
"""
_WORKFLOW_SDK_GUIDE = """\
Advanced workflow reference

- Fresh copies from agent(task, ...) do not inherit the conversation. Supply context in task. system_prompt replaces the role; tools/skills/knowledge narrow access (require system_prompt). A saved subagents/<profile>.md provides persona options. timeout is seconds; worker/sandbox options match run_subagent. spawn(name, **agent_opts) creates a conversation; use sequential s.ask(message, *, schema=None, timeout=None). Use separate sessions for concurrent asks.
- agent and ask return parsed JSON with schema (JSON Schema dict); up to 5 turns to match, then AgentError kind "schema", or "indeterminate" if the agent used tools. schema excludes output_path, which saves the answer in the caller workspace.
  To persist validated JSON, get the value first, then call tool("filesystem.write_file", path=..., content=json.dumps(value, indent=2)). Avoid script-level open() for writes, which repeat on replay. Check for a "Wrote ..." confirmation: errors are returned as text. This requires the owner's filesystem toolkit (use shell() if unavailable), and the node request must fit within 1 MiB. Resume reuses the cached write receipt; rerun the node to recreate a manually deleted file.
- foreach(items, fn) and parallel([fn1, fn2]) return in input order and wait for siblings before raising PartialFailure. max_concurrent caps parallelism; name labels the group; foreach item_label should return room-safe display text. parallel(fn1, fn2) also works; pass callables, not results.
  For PartialFailure e, .ok is a list of succeeded results in input order. .results is a list in input order with None at failed positions; None can be a real result, so check i in e.errors. .errors is a dict[int, BaseException] keyed by 0-based position for failures only; iterate for i, exc in e.errors.items(), not zip(e.items, e.errors). .items is the original foreach() input list in input order, including failed positions, or None for parallel().
- shell(cmd, timeout=3600, tail=2000, ...) returns ShellResult: .ok is true if .exit_code (int) is 0; .output is combined formatted text (last 50 KiB per stream, subject to tailing). The layout is stdout then 'Stderr:' on exit 0, 'Exit code N' then 'Output:'/'Stderr:' on non-zero exit, or 'Stopped after Ns.' on timeout followed by any output sections. Sections appear only for streams with output; tail notices may be included. Redirect stderr in the command (2>/tmp/err.log or 2>/dev/null) when you need clean stdout on success.
  sandbox=True or mount_dir=... selects a sandbox; worker reuses a run-scoped pod; name labels the command; workdir=None uses the default starting directory (an override affects only that command). tool("kit.fn", **kwargs) calls an owner's tool.
- Unsandboxed children have send_peer_message(to, text), read_peer_messages(wait_seconds=0), list_peers(), get_shared_state(key=None), set_shared_state(key, value, expected_version=None), and ask_user(question, options=None). Name peers in prompts; use "*" for unfinished agents or "script" for the parent. Mail to unstarted peers queues. Reads return unread {messages: [{from, text, sent_at}], note?}; waits free a lane until mail or timeout. Use bounded loops of short waits (10-30s).
- In scripts, use send(to, text), inbox(wait_seconds=0), state.get(key, default=None) for the value, or state.get_versioned(key) for {found, value, version}, as in get_shared_state(key) (which also returns key; omit key for the full dict). Pass JSON values directly to state.set(key, value, expected_version=...). Omit expected_version for last-write-wins (state.set returns None), use 0 to create only if absent, or use the read version to update only on a match. On conflict the write returns {key, saved: false, conflict: true, version}; read again with state.get_versioned(key) or get_shared_state(key) before retrying. ask_user(question, options=None) waits without blocking other lanes. Headless runs cannot request input or tool approval.
- phase(title) labels calls (also a context manager); log(text) appends a progress line. status(text) replaces live run progress; status(None) or status("") clears it. now() and random() are remembered across resumes (UTC datetime and float in [0, 1)). tool and shell accept cached=False to repeat external checks on resume.
- Resume reuses results until a changed call (unchanged fan-out branches are retained). Only proven-unstarted effects auto-retry; indeterminate calls may have written. Inspect workflow_read(action="node") and verify effects before authorizing rerun=["n4"]. workflow_read(action="get") shows status, usage and logs. At max_cost_usd, active calls finish and a script whose calls all settled successfully may still return its report; any further work or blocking wait is refused and interrupts the run once idle. Resume with a higher cap to do more work. Top-level room starts normally return jobs; nested/headless calls wait for the report. Room approvals pause the waiting lane.
- Pass mindroom_output_path="..." to workflow_read(action="node") to save the full node detail as JSON.
- Save by run_id and name (1-64 chars, [a-z0-9][a-z0-9_-]{0,63}); document with module docstring and ARGS mapping. Start a saved name, or use run(name, args=None) within a script. Use short 3-6 word titles. For model=, use a listed name or name@level, not the ID in parentheses.
"""
_OWN_RUN = "A call of a run cannot cancel that run or one it is inside. Return from main() or raise to end the script."
_AT_MOST_ONE_SOURCE = "Give at most one of source or path."
_NEEDS_JOBS = "Workflows need background tool jobs. Set background_tool_jobs.enabled: true and do not exclude workflow."
_TURN_NOT_LIVE = "The workflow child turn is not live; nothing was queued."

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
    "resume": frozenset({"run_id", "source", "path", "rerun", "max_cost_usd"}),
    "save": frozenset({"run_id", "name", "description"}),
    "steer": frozenset({"run_id", "node_id", "message"}),
}
_ALLOWED_BY_FUNCTION: dict[str, dict[str, frozenset[str]]] = {
    _WORKFLOW_READ: _READ_ALLOWED,
    _WORKFLOW_WRITE: _WRITE_ALLOWED,
}
_SIBLING_BY_FUNCTION: dict[str, tuple[str, dict[str, frozenset[str]]]] = {
    _WORKFLOW_READ: (_WORKFLOW_WRITE, _WRITE_ALLOWED),
    _WORKFLOW_WRITE: (_WORKFLOW_READ, _READ_ALLOWED),
}
_REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "get": ("run_id",),
    "node": ("run_id", "node_id"),
    "cancel": ("run_id",),
    "resume": ("run_id",),
    "save": ("run_id", "name"),
    "steer": ("run_id", "node_id", "message"),
}


def _validate_workflow_params(
    function_name: str,
    action: object,
    arguments: Mapping[str, Any],
) -> str:
    """Validate workflow action and action-specific parameters, or raise WorkflowRunStoreError."""
    if (
        error := validate_action_params(
            function_name,
            action,
            _ALLOWED_BY_FUNCTION[function_name],
            arguments,
            sibling=_SIBLING_BY_FUNCTION[function_name],
        )
    ) is not None:
        raise WorkflowRunStoreError(error)
    assert isinstance(action, str)
    for key in _REQUIRED_PARAMS.get(action, ()):
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            msg = f"`{key}` is required for action={action!r}."
            raise WorkflowRunStoreError(msg)
    return action


class WorkflowTools(Toolkit, ManagedJobToolkit):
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
        config = self._authoring_context[0]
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
        description = (
            "For agent(..., model=...), use a configured name or name@level, not the ID in parentheses.\n"
            f"{format_model_catalog(config.models)}"
        )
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
        validated = _validate_workflow_params(_WORKFLOW_READ, action, params)
        if validated == "help":
            return await self._help()
        async with _storage() as (store, context):
            if validated == "list":
                return await self._list(store, context)
            assert run_id is not None
            run = await _current_owned_run(store, context, run_id)
            if validated == "node":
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
        action: Literal["start", "cancel", "resume", "save", "steer"],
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
        node_id: str | None = None,
        message: str | None = None,
    ) -> str:
        """Start, cancel, resume, save, or steer durable background Python workflows."""
        arguments: dict[str, Any] = {k: v for k, v in locals().items() if k not in {"self", "action"}}
        validated = _validate_workflow_params(_WORKFLOW_WRITE, action, arguments)
        if validated in ("start", "resume"):
            with workflow_budget_reporting():
                return await self._run_write(validated, arguments)
        assert run_id is not None
        if validated == "cancel":
            return await self._cancel(run_id)
        if validated == "steer":
            assert node_id is not None
            assert message is not None
            return await self._steer(run_id, node_id, message.strip())
        assert name is not None
        async with _storage() as (store, owner):
            run = await run_blocking_until_complete(_owned, store, owner, run_id)
            return await self._save(owner, run, name, description)

    async def _run_write(self, action: str, arguments: dict[str, Any]) -> str:
        budget = current_run_cost_budget()
        if budget is not None and budget.children_exhausted:
            raise WorkflowRunStoreError(budget.child_refusal())
        if (context := _headless_context()) is not None:
            host = context.authority.workflow_host
            assert host is not None
            resume = partial(self._reopen_headless, arguments) if action == "resume" else None
            report = await host.execute(context, arguments, self.limits, resume)
            if budget is not None:
                payload = json.loads(report)
                if workflow_budget_stopped(payload["run_id"]):
                    payload["budget_stopped"] = budget.format_budget_status(stopped=True)
                    return json.dumps(payload, ensure_ascii=False)
            return report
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
                context.config,
                context.agent_name,
                context.execution_identity.room_id,
                context.runtime_paths,
            )
        models = format_model_catalog(config.models if config is not None else {}, prefix="Models")
        agents = config.agents if config is not None else {}
        others = list(agents[agent_name].delegate_to) if agent_name in agents else []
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
                {"id": f"n{node.seq}", "label": node.label, "waiting_on": node.waiting_on}
                for node in calls
                if node.state is WorkflowNodeState.WAITING
            ],
            "failed": [
                {"id": f"n{node.seq}", "label": node.label, "error": node.error}
                for node in calls
                if node.state in _FAILED
            ],
            "nodes": [
                _node_metadata(node)
                | {"status": node.state.value, "error": node.error}
                | ({"links": node.links} if node.links else {})
                | ({"preview": previews[node.key]} if node.key in previews else {})
                | ({"usage": used[node.key]} if node.key in used else {})
                for node in listed
                if (node.kind != "group" or "child_run_id" in node.links) and node.state in shown
            ],
        }
        if include_source:
            status["source"] = run.source
        if messages:
            status["messages"] = await run_blocking_until_complete(all_messages, store, run.run_id)
            status["shared_state"] = await run_blocking_until_complete(all_state, store, run.run_id)
        if run.state in TERMINAL_RUN_STATES:
            # The report, or why there is none, also for a run whose caller is gone.
            status["result"] = run.outcome_text()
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

        detail = _node_detail(node)
        truncated_fields: list[str] = []
        detail["request"], clipped = _node_preview(node.request)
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
                if run.state not in TERMINAL_RUN_STATES:
                    msg = "Cancel the awaiting tool call or headless send to stop a live workflow."
                    raise WorkflowRunStoreError(msg)
                return json.dumps({"run_id": run.run_id, "status": run.state.value})
        engine, context = _runtime()
        run = await asyncio.to_thread(_owned, engine.store, context, run_id)
        # The end of a run waits until its calls have stopped, so a call inside it would wait for itself.
        if (outer := _outer_call()) and await asyncio.to_thread(_in_owner_chain, engine.store, outer[0], run.run_id):
            raise WorkflowRunStoreError(_OWN_RUN)
        ended = await engine.cancel(run.run_id, reason="Cancelled by the agent.")
        return json.dumps({"run_id": ended.run_id, "status": ended.state.value})

    async def _steer(self, run_id: str, node_id: str, message: str) -> str:
        if len(message) > MAX_STEERING_CHARS:
            msg = f"Cannot steer: message exceeds {MAX_STEERING_CHARS} characters."
            raise WorkflowRunStoreError(msg)
        engine, context = _runtime()
        jobs = get_background_runtime(context.runtime_paths)
        if jobs is None:
            raise WorkflowRunStoreError(_NEEDS_JOBS)
        identity = context.execution_identity
        owner = replace(identity, thread_id=identity.resolved_thread_id)
        outer, child = _outer_call(), running_child_run()
        run = await asyncio.to_thread(
            _owned_steering_run,
            engine.store,
            context,
            run_id,
            owner,
            inside=outer[0] if outer else None,
            child_depth=child.child.depth if child else None,
        )
        node = await asyncio.to_thread(engine.store.node_by_id, run.run_id, node_id)
        if run.state not in LIVE_RUN_STATES or engine.closed or engine.is_stopping(run.run_id):
            raise WorkflowRunStoreError(_TURN_NOT_LIVE)
        authorized = engine.authorize(run)
        if authorized is None or isinstance(authorized, str):
            raise WorkflowRunStoreError(authorized or "The workflow grant is not available; nothing was queued.")
        channel = _live_steering_channel(jobs, run, node, owner, context.runtime_paths)
        assert node is not None
        receipt = _queue_workflow_steer(channel, run, message, owner, authorized)
        # A queued update is not undone if the attempt ends or the log is unavailable.
        preview = _clip(" ".join(redact_sensitive_text(message).splitlines()), 160)
        with suppress(SupersededAttemptError, *workflow_store_read_errors()):
            await asyncio.to_thread(
                engine.store.append_log,
                run.run_id,
                run.epoch,
                f"Steering queued for {node_id}: {preview}",
            )
        note = (
            "Delivery is at the next model request. This cannot retract an in-flight tool call or answer an open "
            "ask_user prompt. If the turn ends first, non-delivery is audited."
        )
        if receipt.child_status == "awaiting_approval":
            note += ' The child is waiting for a human decision. Use workflow_write(action="cancel") to stop the run instead.'
        return json.dumps(
            {
                "status": "queued",
                "run_id": run.run_id,
                "node_id": node_id,
                "generation": node.generation,
                "seq": receipt.seq,
                "pending_count": receipt.pending_count,
                "child_status": receipt.child_status,
                "note": note,
            },
        )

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
            return report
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

    async def managed_job(
        self,
        function_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str,
        runtime: ToolJobRuntime,
    ) -> JobSpec | str | None:
        """Return the job of the run a managed `workflow_write(action="start"|"resume")` call starts, or why not.

        Nothing runs here: a start writes its intent, a resume is only checked, and the job's operation, which runs
        only once the runtime admitted the job, takes a resumed run and launches every attempt. Other actions run
        as any tool's call does (None).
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
        except ValueError as exc:
            return str(exc)
        return _run_job(engine, run, job_id, context, self.limits, after=after, refused=refused)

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


def _in_owner_chain(store: WorkflowRunStore, inside: str | None, target: str) -> bool:
    seen: set[str] = set()
    while inside is not None and inside not in seen:
        if inside == target:
            return True
        seen.add(inside)
        enclosing = store.get_run(inside)
        inside = nested_owner_parent(enclosing.owner, enclosing.parent_run_id)
    return False


def _owned_steering_run(
    store: WorkflowRunStore,
    context: ToolRuntimeContext,
    run_id: str,
    owner: ToolExecutionIdentity,
    *,
    inside: str | None,
    child_depth: int | None,
) -> WorkflowRun:
    run = _owned(store, context, run_id)
    saved = parse_tool_execution_identity_payload(run.execution_identity)
    if owner != replace(saved, thread_id=saved.resolved_thread_id) or _in_owner_chain(store, inside, run.run_id):
        raise WorkflowRunNotFoundError(run_id)
    depth = child_depth if child_depth is not None else store.get_run(inside).depth if inside is not None else 0
    if depth != run.depth:
        raise WorkflowRunNotFoundError(run_id)
    return run


def _live_steering_channel(
    jobs: ToolJobRuntime,
    run: WorkflowRun,
    node: WorkflowNode | None,
    owner: ToolExecutionIdentity,
    paths: RuntimePaths,
) -> SteeringChannel:
    if node is not None and not node.stale and node.kind == "session":
        msg = "Steer the session's active turn node, not the spawn session node."
        raise WorkflowRunStoreError(msg)
    if (
        node is None
        or node.stale
        or node.kind not in ("agent", "turn")
        or node.state not in (WorkflowNodeState.RUNNING, WorkflowNodeState.WAITING)
        or (handle := node.handle) is None
        or handle.kind != "job"
        or not (delegation_id := node.links.get("delegation_id"))
    ):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    job = jobs.retained_job(handle.ref)
    if (
        job is None
        or not is_workflow_node_job(job)
        or job.status not in ("running", "awaiting_approval")
        or (job.owner, job.depth) != (owner, run.depth)
    ):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    child = delegation_child(job)
    branch = (run.run_id, node.key, node.generation)
    if (child.workflow_branch, child.delegation_id) != (branch, delegation_id):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    channel = find_workflow_steering_channel(paths.storage_root, job.job_id, branch=branch, delegation_id=delegation_id)
    if channel is None or channel.child_agent_name != child.child_agent_name:
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    return channel


def _queue_workflow_steer(
    channel: SteeringChannel,
    run: WorkflowRun,
    message: str,
    owner: ToolExecutionIdentity,
    context: ToolExecutionContext,
) -> SteeringReceipt:
    try:
        config = authorize_delegation(
            run.agent_name,
            channel.child_agent_name,
            message,
            config=context.current_config,
            runtime_paths=context.runtime_paths,
            execution_identity=owner,
            depth=run.depth,
            grant="workflow",
        )
    except DelegationPendingError as exc:
        raise WorkflowRunStoreError(str(exc)) from exc
    if isinstance(config, str):
        raise WorkflowRunStoreError(config)
    bindings = channel.storage_bindings
    if any(name not in config.agents for name in bindings) or bindings != freeze_delegation_storage(config, bindings):
        msg = "Subagent storage scope changed; nothing was queued."
        raise WorkflowRunStoreError(msg)
    result = channel.enqueue(message)
    if result == "closed":
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    if result == "full":
        msg = f"Cannot steer: this turn already has {MAX_PENDING_STEERS} pending steering messages."
        raise WorkflowRunStoreError(msg)
    if result == "limit":
        msg = f"Cannot steer: this turn reached the limit of {MAX_TOTAL_STEERS_PER_TURN} steering messages."
        raise WorkflowRunStoreError(msg)
    return result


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
        return await _inline_delivery(engine, run, nested=nested)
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


async def _inline_delivery(engine: WorkflowEngine, run: WorkflowRun, *, nested: bool) -> str:
    report = await engine.delivery(run)
    await receive_workflow_attempt_cost(engine.store, run, nested=nested)
    budget = current_run_cost_budget()
    if budget is None or not workflow_budget_stopped(run.run_id):
        return report
    return json.dumps(
        {
            "run_id": run.run_id,
            "status": run.state.value,
            "report": report,
            "budget_stopped": budget.format_budget_status(stopped=True),
        },
        ensure_ascii=False,
    )


async def _resume_cost_limit(
    engine: WorkflowEngine,
    run: WorkflowRun,
    requested: float | None,
    config: Config,
    *,
    nested: bool = False,
) -> float | None:
    budget, remaining = budget_for_child_admission(config, parent_workflow_id=run.parent_run_id if nested else None)
    if budget is None:
        return requested
    if remaining <= 0:
        raise WorkflowRunStoreError(budget.child_refusal())
    if nested:
        return requested
    already = (await run_blocking_until_complete(run_usage, engine.store, run.run_id))["cost_usd"]
    remaining = min(remaining, budget.remaining_child_usd)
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
    return _run_job(engine, run, job_id, context, limits, after=after, resume=request)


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
        job_id = hashlib.sha256(f"workflow_control:{event.event_id}".encode()).hexdigest()
        if job_id in (run.owner, *run.claims):
            # The event took the run before, and its job is no longer kept: delivered again, it starts nothing.
            return False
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
            outcome = await _workflow_job_outcome(engine, await engine.wait(run_id, launch, job_id))
        except WorkflowRunStoreError as exc:
            # Another call took the run: this job owns nothing of it, waits for none of its reports, and says so.
            return BackgroundOutcome("failed", str(exc), encode_result_payload(ToolResultPayload(value=str(exc))))
        if after is not None:
            await after(result=outcome.result)
        return outcome

    def handle(job: BackgroundJob) -> str:
        return json.dumps({"job_id": job.job_id, "run_id": run_id, "status": job.status, "title": run.title})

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
    return _run_job(engine, run, job.job_id, context, limits, resume=job.adapter.get("resume"))


async def _workflow_job_outcome(engine: WorkflowEngine, run: WorkflowRun) -> BackgroundOutcome:
    """Return how the job of an ended run ends: with what the run delivers."""
    if run.state not in TERMINAL_RUN_STATES:
        raise ValueError(run.state)
    status = cast('Literal["completed", "failed", "cancelled", "interrupted"]', run.state.value)
    text = await engine.delivery(run)
    return BackgroundOutcome(status, text, encode_result_payload(ToolResultPayload(value=text)))


def _node_metadata(node: WorkflowNode) -> dict[str, object]:
    return {
        "id": f"n{node.seq}",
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


def _node_detail(node: WorkflowNode) -> dict[str, object]:
    return _node_metadata(node) | {"state": node.state.value, "request": node.request, "links": node.links}


def _serialize_full_node_detail(store: WorkflowRunStore, node: WorkflowNode, max_bytes: int) -> str:
    detail = _node_detail(node)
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
    return "inline:" + call_job_id(context.execution_identity, call.context.run_id, call.context.call_id)
