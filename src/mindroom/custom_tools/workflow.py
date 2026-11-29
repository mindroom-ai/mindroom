"""The `workflow` toolkit: start a workflow run as a background job, read it, cancel it, and resume it."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import math
from collections import Counter
from dataclasses import fields
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from mindroom.background_tasks import run_blocking_or_compensate
from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.config.resolution import authored_tool_entries
from mindroom.constants import RuntimePaths  # noqa: TC001  # resolved by tool contract introspection
from mindroom.delegation.lifecycle import running_child_id, running_child_run
from mindroom.matrix.event_types import WORKFLOW_ANSWER_EVENT_TYPE
from mindroom.matrix.state import resolve_room_aliases
from mindroom.script_runs.manager import workflow_placement
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import (
    BackgroundOutcome,
    JobSpec,
    ManagedJobToolkit,
    call_job_id,
    get_background_runtime,
    workflow_job_standing,
)
from mindroom.tool_jobs.settings import background_tool_jobs_enabled, toolkit_is_background_excluded
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.invocation import current_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import get_tool_runtime_context, tool_runtime_context
from mindroom.tool_system.settings import resolve_tool_settings
from mindroom.tool_system.tool_hooks import dispatch_external_tool_hooks
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.tools.native_helpers import validate_action_params
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.
from mindroom.workflow_runs.answers import handle_workflow_answer
from mindroom.workflow_runs.limits import WorkflowLimits, ceiling, limit_reached, run_usage
from mindroom.workflow_runs.models import (
    LIVE_NODE_STATES,
    TERMINAL_RUN_STATES,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    display_run_status,
    new_workflow_run_id,
)
from mindroom.workflow_runs.nodes import resolve_source
from mindroom.workflow_runs.peers import all_messages, all_state
from mindroom.workflow_runs.replay import calling_node, nested_key, result_digest
from mindroom.workflow_runs.saved import list_saved, save_source
from mindroom.workflow_runs.store import WorkflowRunNotFoundError, WorkflowRunStoreError, owned_run

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio

    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode

_WORKFLOW_READ = "workflow_read"
_WORKFLOW_WRITE = "workflow_write"
_WORKFLOW_WRITE_DESCRIPTION = """\
Run durable background Python workflows for parallel agent or tool work.
- `start`: pass exactly one of `source` (Python), `path` (workspace file), or `name` (saved workflow). Optional: `args` (JSON object), `title`, `max_concurrent`, `resource_profile`, `max_cost_usd`. Top-level runs return a handle and deliver their report through a background job; nested calls wait for the report.
- `resume`: continue an ended run by `run_id`; optionally edit with `source` or `path`, pass `rerun=["n4"]`, or raise `max_cost_usd`.
- `cancel`: stop a run by `run_id`, keeping completed calls for resume.
- `save`: save a run's script by `run_id` and `name` to `workflows/<name>.py`, with an optional `description`.

    from mindroom.workflow import agent

    def main(args):
        topic = args["topic"]
        return agent(f"Summarize {topic} and cite sources.")

MindRoom calls `main(args)` synchronously and accepts a text or JSON report. Resume replays Python and reuses saved calls; make writes through `shell()`, `tool()`, or `agent()`, not plain Python. Verify the effects of indeterminate calls before rerunning them.
Call workflow_read(action="help") for the full mindroom.workflow SDK reference and available agents/models.
"""
_WORKFLOW_SDK_GUIDE = """\
Script authoring (`action="start"`):
Define `def main(args):` returning the final report (str or JSON); MindRoom calls `main`—do not call it yourself.
Use 3-6 word titles and saved names of 1-64 characters matching `[a-z0-9][a-z0-9_-]{0,63}`; optionally document saved scripts with the first line of a module docstring and `ARGS = {"arg": "meaning"}`.

    from mindroom.workflow import (agent, foreach, parallel, spawn, ask_user, shell, tool, phase, log,
                                   run, send, inbox, state, now, random, PartialFailure)
    def main(args):
        phase("Research")
        try: notes = foreach(args["topics"], lambda t: agent(f"Research {t}. Cite sources."))
        except PartialFailure as e: notes = e.ok  # or leave uncaught to fail run
        draft = agent("Write report:\\n\\n" + "\\n\\n".join(notes))
        for _ in range(3):
            chk = agent("List factual issues:\\n\\n" + draft, schema={"type": "object", "required": ["problems"],
                        "properties": {"problems": {"type": "array", "items": {"type": "string"}}}})
            if not chk["problems"]: break
            draft = agent(f"Fix: {chk['problems']}\\n\\n{draft}")
        return draft
    # Multi-turn loop: dev, rev = spawn("dev"), spawn("rev", system="Review diffs. Reply APPROVE or list issues.")
    #   tests, r = shell(cmd), rev.ask("Review `git diff main`."); dev.ask(f"Fix:\\n{tests.output}\\n{r}")
    # Peers: parallel([lambda: agent("Propose API to 'fe' via send_peer_message; poll read_peer_messages(20) x4; set_shared_state('contract', d); send DONE.", name="be"),
    #                  lambda: agent("Poll read_peer_messages(20) x4; reply via send_peer_message; stop on DONE.", name="fe")]); return state.get("contract")

SDK:
- agent(prompt, *, schema=None, name=None, agent=None, model=None, system=None, tools=None, skills=None, knowledge=None, profile=None, minimal=False, timeout=None, output_path=None, dedicated_worker=None, resource_profile=None, sandbox=None, mount_dir=None, mount_read_only=None): fresh copy of you (all tools, no conversation memory—include full context in prompt); returns text or parsed JSON if schema (JSON Schema dict; retries up to 5 turns, then AgentError kind "schema", or "indeterminate" if a turn used tools; mutually exclusive with output_path). agent="other" runs that configured agent; name is label/peer address only. model: from Models below. system: replaces prompt; tools/skills/knowledge: subset lists (require system). profile: subagents/<profile>.md. minimal=True: cheap single-shell copy. timeout: seconds before cancel. output_path: also writes returned answer to caller workspace file. dedicated_worker=True: isolated container; resource_profile: worker size. sandbox=True (or mount_dir with optional mount_read_only=True on self-copy): isolated K8s sandbox pod with only shell/filesystem (no credentials, memory, skills, knowledge, or peer mail). Failures raise AgentError.
- foreach(items, fn, *, max_concurrent=None) / parallel([fn1, fn2], *, max_concurrent=None): run in parallel (up to max_concurrent), returning ordered results (use foreach over items, not lambda lists; may nest). On any failure, waits for siblings then raises PartialFailure (.ok, .results, .errors; uncaught fails run).
- s = spawn(name, **agent_opts): stateful session; s.ask(message, *, schema=None, timeout=None) continues it (concurrent asks on one session fail; run two sessions via parallel).
- ask_user(question, options=None): asks user in thread (option buttons or free text); only this branch waits while parallel branches continue.
- shell(command, *, timeout=3600, tail=2000, cached=True, worker=None, resource_profile=None, sandbox=None, mount_dir=None, mount_read_only=None, workdir=None) -> .ok, .exit_code, .output (last 50 KiB max; redirect to file for more; worker= reuses a run-scoped K8s pod, sandbox=True/mount_dir= without worker= runs an ephemeral sandbox pod). workdir changes only this command's starting directory. tool(toolkit, function, /, *, cached=True, **arguments) calls any other tool of yours.
- phase(title) groups calls (or use with phase(title):); log(text) emits progress; run(name, args=None) runs a saved workflow inline. now() and random() return a UTC datetime and a float in [0, 1), respectively, both remembered across resume.
- Peers & shared state: every unsandboxed workflow agent automatically has send_peer_message(to, text), read_peer_messages(wait_seconds=0), list_peers(), get_shared_state(key=None), set_shared_state(key, value), ask_user(question, options=None). Address by name, "*" (all unfinished agents), or "script"; tell agents in prompts whom to message. Unread-only cursor: read_peer_messages/inbox return {messages: [{from, text, sent_at}], note?}; waiting frees slot until mail or timeout ("No message arrived within <N> s.")—prefer short bounded loops (10-30s x N rounds); mail to unstarted peers is queued. Script uses send(to, text), inbox(wait_seconds=0), state.get(key, default=None) (returns value directly), state.set(key, value). set_shared_state/state.set accept raw JSON values (don't json.dumps), last-write-wins (one writer/key); get_shared_state(key) returns {key, found, value} (or full dict if omitted).

Durability & execution:
- Every agent/tool/shell result is persisted; Python glue re-runs on resume—do all writes (files/git/HTTP) via shell(), tool(), or agent(), never plain Python. Use SDK now()/random() in prompts. Pass cached=False to shell()/tool() to re-run external checks on every resume.
- `action="resume"` reuses saved calls up to the first change (and unchanged foreach/parallel items), rerunning changed calls and everything after. Only proven-unstarted calls auto-retry; calls that may have written (raised tool, agent with tool calls) end indeterminate—check effects, then pass in `rerun`.
- `action="start"` returns `{run_id, job_id, status, title}` immediately (delivers full report on finish; top-level calls require `background_tool_jobs.enabled: true`, while nested calls wait inline; reports with failed calls note it on line 1). `workflow_read(action="get")` shows calls, log tail and cost; `workflow_read(action="node")` inspects a call before deciding whether to rerun it. Uncapped unless `max_cost_usd` is set (stops starting calls at limit, finishes running ones, ends interrupted—resume with higher `max_cost_usd`). Agents needing approval wait for user without failing.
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
        {"source", "path", "name", "args", "title", "max_concurrent", "resource_profile", "max_cost_usd"},
    ),
    "cancel": frozenset({"run_id"}),
    "resume": frozenset({"run_id", "source", "path", "rerun", "max_cost_usd"}),
    "save": frozenset({"run_id", "name", "description"}),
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
        super().__init__(name="workflow")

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
        if validated == "list":
            return await self._list()
        if validated == "help":
            return await self._help()
        assert run_id is not None
        if validated == "node":
            assert node_id is not None
            return await self._node(run_id, node_id)
        return await self._get(
            run_id,
            nodes="active" if nodes is None else nodes,
            messages=bool(messages),
            include_source=bool(include_source),
        )

    @tool(description=_WORKFLOW_WRITE_DESCRIPTION, offer_background_after=True, offer_output_path=False)
    async def workflow_write(
        self,
        action: Literal["start", "cancel", "resume", "save"],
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
    ) -> str:
        """Start, cancel, resume, or save durable background Python workflows."""
        arguments: dict[str, Any] = {k: v for k, v in locals().items() if k not in {"self", "action"}}
        validated = _validate_workflow_params(_WORKFLOW_WRITE, action, arguments)
        if validated == "start":
            return await self._start(arguments)
        if validated == "cancel":
            assert run_id is not None
            return await self._cancel(run_id)
        if validated == "resume":
            return await self._resume(arguments)
        assert run_id is not None
        assert name is not None
        return await self._save(run_id, name, description)

    async def _start(self, arguments: dict[str, Any]) -> str:
        engine, context = _waiting_runtime()
        outer = _outer_call()
        # A run inside a run is found by its script, which is read once, here, for its key and for the run.
        if outer is None:
            text, origin, stopped = None, _inline_origin(context), None
        else:
            text = await resolve_source(engine, context, arguments)
            origin = nested_key(outer, text, arguments.get("args"))
            stopped = _resumable_child(engine, outer, text, arguments) if running_child_run() is None else None
        if stopped is not None and outer is not None:
            op = partial(self._continue_child, engine, context, origin, outer, stopped, arguments)
        else:
            op = partial(self._reserve, engine, context, origin, arguments, outer=outer, source=text)
        return await engine.delivery(await engine.attend(origin, op, context, self.limits))

    async def _help(self) -> str:
        config, agent_name, room_id, paths = self._authoring_context
        context = get_tool_runtime_context()
        if context is not None:
            config, agent_name, room_id, paths = (
                context.config,
                context.agent_name,
                context.room_id,
                context.runtime_paths,
            )
        models = sorted((config.models if config is not None else {}).items())
        levels = [f"{name}@{model.reasoning.levels[-1]}" for name, model in models if model.reasoning]
        effort = f" (add an effort as in {levels[0]})" if levels else ""
        model_names = ", ".join(name for name, _ in models) or "none configured"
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
            f"{_WORKFLOW_SDK_GUIDE}\nModels: {model_names}{effort}."
            f"\nAgents you can run with agent=: {', '.join(others) or 'none beyond your own'}."
            f"\nSaved workflows: {json.dumps(saved, ensure_ascii=False)}"
        )

    async def _get(self, run_id: str, *, nodes: str, messages: bool, include_source: bool) -> str:
        if nodes not in _NODE_FILTERS:
            msg = f"Invalid nodes filter {nodes!r}. Expected one of: active, failed, all."
            raise WorkflowRunStoreError(msg)
        engine, context = _runtime()
        run = _owned(engine, context, run_id)
        listed = await asyncio.to_thread(engine.store.nodes, run.run_id, light=True)
        calls = [node for node in listed if node.kind != "group"]
        shown = _NODE_FILTERS[nodes]
        previews = await asyncio.to_thread(engine.store.node_previews, run.run_id) if nodes == "all" else {}
        logs = await asyncio.to_thread(engine.store.log, run.run_id, _LOG_LINES, attempt=run.attempt)
        # What each call used, over every time it ran; a call that asked no model has none.
        summary = await asyncio.to_thread(engine.store.usage_summary, run.run_id, attempt=run.attempt)
        used = summary.by_node
        status: dict[str, Any] = {
            "run_id": run.run_id,
            "title": run.title,
            "status": display_run_status(run, calls),
            "attempt": run.attempt,
            "started_at": run.created_at,
            "ended_at": run.finished_at,
            "max_cost_usd": run.max_cost_usd,
            "runtime_seconds_left": run.runtime_seconds_left,
            "logs": [_clip(line, _LOG_LINE_CHARS) for line in logs],
            "counts": dict(Counter(node.state.value for node in calls)),
            "usage": await asyncio.to_thread(run_usage, engine.store, run.run_id, root_summary=summary),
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
            status["messages"] = await asyncio.to_thread(all_messages, engine.store, run.run_id)
            status["shared_state"] = await asyncio.to_thread(all_state, engine.store, run.run_id)
        if run.state in TERMINAL_RUN_STATES:
            # The report, or why there is none, also for a run whose caller is gone.
            status["result"] = run.outcome_text()
        return json.dumps(status, indent=2)

    async def _node(self, run_id: str, node_id: str) -> str:
        engine, context = _runtime()
        run = _owned(engine, context, run_id)
        node = await asyncio.to_thread(engine.store.node_by_id, run.run_id, node_id)
        if node is None:
            msg = f"Run {run.run_id} has no call {node_id}."
            raise WorkflowRunStoreError(msg)
        detail = _node_metadata(node) | {
            "state": node.state.value,
            "request": _node_preview(node.request),
            "links": node.links,
        }
        if (error := node.error) is not None:
            detail["error"] = error | {"message": _node_preview(error["message"])} if "message" in error else error
        else:
            # Use the prefix in the row rather than loading a file-backed result.
            detail["result"] = _node_preview(node.result, truncated=node.result_file is not None)
        return json.dumps(detail, indent=2, ensure_ascii=False)

    async def _cancel(self, run_id: str) -> str:
        engine, context = _runtime()
        run = _owned(engine, context, run_id)
        # The end of a run waits until its calls have stopped, so a call inside it would wait for itself.
        inside = (_outer_call() or (None,))[0]
        while inside is not None:
            if inside == run.run_id:
                raise WorkflowRunStoreError(_OWN_RUN)
            inside = engine.store.get_run(inside).parent_run_id
        ended = await engine.cancel(run.run_id, reason="Cancelled by the agent.")
        return json.dumps({"run_id": ended.run_id, "status": ended.state.value})

    async def _resume(self, arguments: dict[str, Any]) -> str:
        engine, context = _waiting_runtime()
        origin = _inline_origin(context)
        run, request = await _resumption(engine, context, arguments, self.limits, owner=origin)
        if run.owner != origin and (report := run.claims.get(origin)) is not None:
            # This call took the run before and another has it now: it gets the report of its own attempt.
            return report
        # The call owns the run it takes, as an inline start owns the run it reserves: its leaving stops that run.
        reopen = partial(engine.reopen, run.run_id, context, limits=self.limits, owner=origin, **request)
        return await engine.delivery(await engine.attend(origin, reopen, context, self.limits))

    async def _list(self) -> str:
        engine, context = _runtime()
        runs = await asyncio.to_thread(
            engine.store.list_runs,
            agent_name=context.agent_name,
            owner_user_id=context.requester_id,
            room_id=context.room_id,
            thread_root_event_id=context.resolved_thread_id,
            top_level_only=True,
            limit=20,
        )
        saved = await _saved(context)
        statuses = {
            run.run_id: display_run_status(run, await asyncio.to_thread(engine.store.nodes, run.run_id, light=True))
            for run in runs
            if run.state in (WorkflowRunState.STARTING, WorkflowRunState.WAITING)
        }
        payload = {
            "runs": [
                {
                    "run_id": run.run_id,
                    "title": run.title,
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

    async def _save(self, run_id: str, name: str, description: str | None) -> str:
        engine, context = _runtime()
        run = _owned(engine, context, run_id)
        try:
            workspace = await asyncio.to_thread(context.agent_workspace_root, create=True)
            await asyncio.to_thread(save_source, workspace, name, run.source, description)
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
            # The plugins' hooks of a call, which the job's own task does not run for it: a decline reserves nothing.
            hooks = partial(
                dispatch_external_tool_hooks,
                execution_identity=context.execution_identity,
                config=context.config,
                runtime_paths=context.runtime_paths,
                tool_name=function_name,
                arguments=arguments,
            )
            if (declined := await hooks(before=True, registered_toolkit="workflow")) is not None:
                await hooks(before=False, result=declined, blocked=True)
                return declined
            after = partial(hooks, before=False)
            if action == "resume":
                return await _resume_job(engine, context, arguments, self.limits, job_id, runtime, after=after)
            run = await self._reserve(engine, context, job_id, arguments, job_id=job_id)

            async def refused() -> bool:
                return await asyncio.to_thread(engine.store.delete_intent, run.run_id, job_id, run.epoch)
        except ValueError as exc:
            return str(exc)
        return _run_job(engine, run, job_id, context, self.limits, after=after, refused=refused)

    async def _reserve(
        self,
        engine: WorkflowEngine,
        context: ToolRuntimeContext,
        origin: str,
        arguments: Mapping[str, Any],
        job_id: str | None = None,
        outer: tuple[str, str, int] | None = None,
        source: bytes | None = None,
    ) -> WorkflowRun:
        """Check one start and write its intent, or return the run *origin* reserved before; a refusal raises.

        *job_id* names the job the run is reserved for, which no call that waits for its run itself has. *outer* is
        the call of a run that this start is made in: the new run is a run inside that one, under that call, and
        *source* is its script as its key was made from.
        """
        title = arguments.get("title")
        raw_max_concurrent = arguments.get("max_concurrent")
        max_concurrent = 16 if raw_max_concurrent is None else raw_max_concurrent
        if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 1:
            msg = "max_concurrent must be a whole number of at least 1."
            raise WorkflowRunStoreError(msg)
        max_cost = _validated_max_cost_usd(arguments.get("max_cost_usd"))
        # The operator's ceiling is the most a start may ask for.
        max_concurrent = min(max_concurrent, self.limits.max_concurrent_agents or max_concurrent)
        placement = workflow_placement(context.config, context.runtime_paths)
        if placement not in ("worker", "local"):
            raise WorkflowRunStoreError(placement)
        raw = await resolve_source(engine, context, arguments) if source is None else source
        text = _preflight(raw)
        hours = self.limits.max_runtime_hours
        intent = WorkflowRun(
            run_id=new_workflow_run_id(),
            agent_name=context.agent_name,
            owner_user_id=context.requester_id,
            room_id=context.room_id,
            thread_root_event_id=context.resolved_thread_id,
            execution_identity=serialize_tool_execution_identity(context.execution_identity),
            # The tools a narrowed agent was left with are the run's, whatever its agent has, and a run inside a
            # run has no more than that run.
            persona=ceiling(context, engine.store.get_run(outer[0]).persona if outer else None),
            # Kept whole: a frame that shows it shortens it.
            title=str(title) if title else None,
            source=text,
            source_digest=hashlib.sha256(text.encode()).hexdigest(),
            args=arguments.get("args"),
            max_concurrent=max_concurrent,
            max_cost_usd=max_cost,
            resource_profile=arguments.get("resource_profile"),
            runtime_seconds_left=hours * 3600 if hours else None,
            origin_job_id=origin,
            owner=origin,
            job_id=job_id,
            parent_run_id=outer[0] if outer else None,
            parent_node_key=outer[1] if outer else None,
            # The agents the run runs are subagents of the one that starts it, one level below it. A script that
            # starts a run is no agent: its run's agents are as deep as its own.
            depth=child.child.depth
            if (child := running_child_run()) is not None
            else engine.store.get_run(outer[0]).depth
            if outer
            else 0,
        )
        store = engine.store

        def take_back(reserved: tuple[WorkflowRun, bool]) -> None:
            if reserved[1]:
                store.delete_intent(reserved[0].run_id, origin, 0)

        # On a thread, where it waits for the store's writer. A call cancelled meanwhile takes back the intent it
        # wrote; the engine keeps an inline caller's cancellation away from here and ends the run itself.
        reserve = partial(store.reserve_run, intent, max_active=self.limits.max_concurrent_runs)
        run, created = await run_blocking_or_compensate(reserve, take_back)
        if outer is not None and created:
            await engine.nest(run)
        return run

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
            max_cost_usd=_validated_max_cost_usd(arguments.get("max_cost_usd")),
            limits=self.limits,
            owner=origin,
            epoch=child.epoch,
            persona=ceiling(context, engine.store.get_run(outer[0]).persona),
        )
        await engine.nest(reopened)
        return reopened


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
    context: ToolRuntimeContext,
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
    max_cost = _validated_max_cost_usd(arguments.get("max_cost_usd"))
    if source is not None and path is not None:
        raise WorkflowRunStoreError(_AT_MOST_ONE_SOURCE)
    run = _owned(engine, context, str(arguments.get("run_id")))
    if accepted is not None or owner in (run.owner, *run.claims):
        return run, accepted or {}
    engine.resumable(run.run_id, context, rerun, limits, max_cost_usd=max_cost)
    delivered = ("absent", "stopped", "ended")
    if run.job_id is not None and workflow_job_standing(context.runtime_paths, run.job_id) not in delivered:
        msg = f"Run {run.run_id} is still delivering its report. Try again in a moment."
        raise WorkflowRunStoreError(msg)
    text = None
    if source is not None or path is not None:
        text = _preflight(await engine.scripts.resolve_source(context, source=source, path=path))
    # What the resume may hand on: the turn's persona, and no more than the run its call is made in keeps.
    outer = _outer_call()
    persona = ceiling(context, engine.store.get_run(outer[0]).persona if outer else None)
    request: dict[str, Any] = {"source": text, "rerun": list(rerun), "epoch": run.epoch, "persona": persona}
    if max_cost is not None:
        request["max_cost_usd"] = max_cost
    return run, request


def _preflight(raw: bytes) -> str:
    """Compile without executing and validate a plain entry point before trailing declarations."""
    filename = "<workflow>"
    try:
        tree = ast.parse(raw, filename=filename)
        compile(tree, filename, "exec")
    except SyntaxError as exc:
        location = f" on line {exc.lineno}" if exc.lineno is not None else ""
        msg = f"SyntaxError{location}: {exc.msg}"
        raise WorkflowRunStoreError(msg) from exc
    # Look past declarations such as ARGS and helpers; leave dynamic cases to the worker.
    for main in reversed(tree.body):
        if isinstance(main, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if main.name != "main" and not main.decorator_list:
                continue
        elif isinstance(main, (ast.Assign, ast.AnnAssign)):
            targets = main.targets if isinstance(main, ast.Assign) else [main.target]
            if all(isinstance(target, ast.Name) and target.id != "main" for target in targets):
                continue
        break
    else:
        return raw.decode()
    if isinstance(main, (ast.FunctionDef, ast.AsyncFunctionDef)) and main.name == "main" and not main.decorator_list:
        if isinstance(main, ast.AsyncFunctionDef):
            msg = f"Line {main.lineno}: main(args) must be synchronous; use def main(args)."
            raise WorkflowRunStoreError(msg)
        args = main.args
        positional = len(args.posonlyargs) + len(args.args)
        if (positional == 0 and args.vararg is None) or positional - len(args.defaults) > 1 or None in args.kw_defaults:
            msg = f"Line {main.lineno}: main must accept one positional argument; use def main(args)."
            raise WorkflowRunStoreError(msg)
    return raw.decode()


def _validated_max_cost_usd(value: object) -> float | None:
    """Return *value* as a positive finite USD amount, None when omitted, or raise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        msg = "max_cost_usd must be a positive amount in USD."
        raise WorkflowRunStoreError(msg)
    return float(value)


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
        run = workflows.store.get_run(str(content.get("run")))
        if (workflows.served_by(run), run.owner_user_id, run.room_id, run.thread_root_event_id) != where:
            return False
        context = workflows.authorize(run)
        if (
            context is None
            or isinstance(context, str)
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

    return JobSpec(
        tool_name="workflow",
        kind="workflow",
        toolkit_name="workflow",
        # Never changed afterwards, so a redelivered call names the same job and reattaches to it.
        adapter={"workflow_job": job_id, "workflow": run_id} | ({"resume": resume} if resume is not None else {}),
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
        run = engine.store.get_run(run_id)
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
    run = engine.store.get_run(str(job.adapter.get("workflow")))
    if run.owner == job.job_id and run.state in TERMINAL_RUN_STATES:
        return await _workflow_job_outcome(engine, run)
    limits = workflow_limits(context, run.agent_name)
    return _run_job(engine, run, job.job_id, context, limits, resume=job.adapter.get("resume"))


def workflow_limits(context: ToolRuntimeContext, agent_name: str) -> WorkflowLimits:
    """Return the limits the agent's `workflow` entry sets now, for a run that goes on with no call of the toolkit."""
    entries = authored_tool_entries(context.config, agent_name)
    overrides = next((entry.tool_config_overrides for entry in entries if entry.name == "workflow"), None)
    target = context.resolve_worker_target()
    allowed = context.config.get_worker_grantable_credentials() if target.worker_scope is not None else None
    settings = resolve_tool_settings(
        "workflow",
        context.runtime_paths,
        tools=config_plugins(context.config, context.runtime_paths).tools,
        worker_target=target,
        allowed_shared_services=allowed,
        tool_config_overrides=overrides,
    )
    names = {limit.name for limit in fields(WorkflowLimits)}
    limits: dict[str, Any] = {name: value for name, value in settings.values.items() if name in names}
    return WorkflowLimits(**limits)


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
    }


def _node_preview(value: object, *, truncated: bool = False) -> object:
    """Keep small values and null as JSON; return a text preview when the value is too large or incomplete."""
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if not truncated and len(text) <= _NODE_DETAIL_CHARS:
        return value
    return _clip(text, _NODE_DETAIL_CHARS, truncated=truncated)


def _clip(text: str, limit: int, *, truncated: bool = False) -> str:
    return text[: limit - len(_TRUNCATED)] + _TRUNCATED if truncated or len(text) > limit else text


async def _saved(context: ToolRuntimeContext) -> list[dict[str, object]]:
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
    if running_child_id() is None and not _jobs_enabled(context):
        # A top-level call is a job or nothing.
        raise WorkflowRunStoreError(_NEEDS_JOBS)
    return engine, context


def _owned(engine: WorkflowEngine, context: ToolRuntimeContext, run_id: str) -> WorkflowRun:
    return owned_run(engine.store, run_id, agent_name=context.agent_name, requester_id=context.requester_id)


def _jobs_enabled(context: ToolRuntimeContext) -> bool:
    config, paths = context.config, context.runtime_paths
    return background_tool_jobs_enabled(config, paths) and not toolkit_is_background_excluded("workflow", config, paths)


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
