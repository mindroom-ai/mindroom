"""Shared workflow source preflight, operator limits, and durable admission."""

from __future__ import annotations

import ast
import asyncio
import hashlib
from contextlib import nullcontext, suppress
from dataclasses import fields, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.approval.tool_approval import ToolApprovalScriptError, evaluate_tool_approval
from mindroom.background_tasks import run_blocking_or_compensate
from mindroom.budgets.run_budget import current_run_cost_budget
from mindroom.config.resolution import authored_tool_entries
from mindroom.delegation.lifecycle import budget_for_child_admission, running_child_run
from mindroom.delegation.personas import persona_allows
from mindroom.delegation.workers import resource_profiles_available
from mindroom.failure_text import failure_text
from mindroom.script_runs.manager import workflow_placement
from mindroom.tool_jobs.settings import background_tool_jobs_enabled, toolkit_is_background_excluded
from mindroom.tool_system.agent_tools import room_turn_offers
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.settings import resolve_tool_settings
from mindroom.tool_system.tool_hooks import dispatch_external_tool_hooks
from mindroom.tool_system.worker_routing import durable_conversation_scope, serialize_tool_execution_identity
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, TurnRestrictions
from mindroom.workflow_runs.limits import WorkflowLimits, ceiling, workflow_cost_limit
from mindroom.workflow_runs.models import WorkflowRun, new_workflow_run_id
from mindroom.workflow_runs.nodes import resolve_source
from mindroom.workflow_runs.saved import source_description
from mindroom.workflow_runs.store import WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.workflow_runs.engine import WorkflowEngine

__all__ = [
    "authorize_direct_start",
    "masked_failure_error",
    "preflight_source",
    "require_workflow_placement",
    "reserve_workflow",
    "start_workflow_hooks",
    "validate_max_concurrent",
    "workflow_jobs_enabled",
    "workflow_limits",
    "workflow_resource_profiles_available",
]


def workflow_jobs_enabled(config: Config, paths: RuntimePaths) -> bool:
    """Whether a top-level workflow call may start background work."""
    return background_tool_jobs_enabled(config, paths) and not toolkit_is_background_excluded("workflow", config, paths)


async def authorize_direct_start(
    context: ToolRuntimeContext,
    arguments: dict[str, Any],
) -> Callable[..., Awaitable[str | None]]:
    """Apply the tool boundary for a direct start and return its terminal observer."""
    if context.turn_restrictions.no_tools:
        raise WorkflowRunStoreError(NO_TOOLS_DENIAL_MESSAGE)
    config, paths, agent = context.current_config, context.runtime_paths, context.agent_name
    ceiling(context)  # A run cannot retain a turn's function filter.
    kept = context.persona.tools if context.persona is not None else None
    if (
        not workflow_jobs_enabled(config, paths)
        or not room_turn_offers(config, agent, "workflow")
        or (kept is not None and not persona_allows(kept, "workflow", "workflow_write"))
    ):
        msg = "This turn cannot start workflows."
        raise WorkflowRunStoreError(msg)
    call = {"action": "start", **arguments}
    try:
        needs_approval, _ = await evaluate_tool_approval(config, paths, "workflow_write", call, agent, None)
    except ToolApprovalScriptError:
        needs_approval = True
    if needs_approval:
        msg = "Starting this workflow requires tool approval."
        raise WorkflowRunStoreError(msg)
    return await start_workflow_hooks(context, call, hidden=True)


def masked_failure_error(error: BaseException, mask: Callable[[str], str]) -> tuple[str, BaseException]:
    """Redact a failure for display without replacing an exception whose text is already safe."""
    raw = failure_text(error)
    text = mask(raw)
    return text, error if text == raw else WorkflowRunStoreError(text)


async def start_workflow_hooks(
    context: ToolExecutionContext,
    arguments: dict[str, Any],
    *,
    hidden: bool = False,
    mask_failure: Callable[[str], str] | None = None,
) -> Callable[..., Awaitable[str | None]]:
    """Return the after hook, or close the hook pair before rejecting the call."""

    async def hooks(**kwargs: Any) -> str | None:  # noqa: ANN401 - forward the phase's hook arguments
        with (
            tool_runtime_context(replace(context, tool_calls_shown=False))
            if hidden and isinstance(context, ToolRuntimeContext)
            else nullcontext()
        ):
            return await dispatch_external_tool_hooks(
                execution_identity=context.execution_identity,
                config=context.current_config if hidden else context.config,
                runtime_paths=context.runtime_paths,
                tool_name="workflow_write",
                arguments=arguments,
                **kwargs,
            )

    after = partial(hooks, before=False)
    try:
        declined = await hooks(before=True, registered_toolkit="workflow")
    except (Exception, asyncio.CancelledError) as error:
        with suppress(Exception, asyncio.CancelledError):
            report = error if mask_failure is None else masked_failure_error(error, mask_failure)[1]
            await after(error=report)
        raise
    if declined is not None:
        if mask_failure is not None:
            declined = mask_failure(declined)
        await after(result=declined, blocked=True)
        raise WorkflowRunStoreError(declined)
    return after


def require_workflow_placement(config: Config, paths: RuntimePaths) -> None:
    """Refuse admission where no workflow runner is available."""
    if (placement := workflow_placement(config, paths)) not in ("worker", "local"):
        raise WorkflowRunStoreError(placement)


def workflow_resource_profiles_available(config: Config, paths: RuntimePaths) -> bool:
    """Return whether workflows run on a worker that can enforce resource profiles."""
    return workflow_placement(config, paths) == "worker" and resource_profiles_available(paths)


async def reserve_workflow(  # noqa: C901 - check and reserve the same intent for both first and repeated delivery
    limits: WorkflowLimits,
    engine: WorkflowEngine,
    context: ToolExecutionContext,
    origin: str,
    arguments: Mapping[str, Any],
    job_id: str | None = None,
    outer: tuple[str, str, int] | None = None,
    source: bytes | None = None,
    *,
    standalone: bool = False,
) -> WorkflowRun:
    """Reserve a checked start, or return the intent already saved for this origin.

    Nested starts carry their outer call and its resolved source. Inline starts have no job ID.
    """
    title = arguments.get("title")
    raw_max_concurrent = arguments.get("max_concurrent")
    max_concurrent = validate_max_concurrent(16 if raw_max_concurrent is None else raw_max_concurrent)
    max_cost = workflow_cost_limit(arguments.get("max_cost_usd"))
    # The operator's ceiling is the most a start may ask for.
    max_concurrent = min(max_concurrent, limits.max_concurrent_agents or max_concurrent)
    if max_concurrent.bit_length() > 63:  # SQLite stores signed 64-bit integers.
        msg = "max_concurrent is too large for the workflow store."
        raise WorkflowRunStoreError(msg)
    require_workflow_placement(context.config, context.runtime_paths)
    if arguments.get("resource_profile") is not None and not workflow_resource_profiles_available(
        context.config,
        context.runtime_paths,
    ):
        msg = "resource_profile requires a workflow worker backend with enforceable resource profiles."
        raise WorkflowRunStoreError(msg)
    if standalone:
        # The host ledger governs this root directly; its spend and headroom aren't durable workflow usage.
        budget = current_run_cost_budget()
    else:
        budget, remaining, scope_key = budget_for_child_admission(
            context.config,
            parent_workflow_id=outer[0] if outer is not None else None,
        )
        if budget is not None:
            if remaining <= 0:
                raise WorkflowRunStoreError(budget.child_refusal(scope_key))
            if outer is None:
                max_cost = remaining if max_cost is None else min(max_cost, remaining)
    raw = await resolve_source(engine, context, arguments) if source is None else source
    text = preflight_source(raw)
    raw_desc = arguments.get("description")
    description = (str(raw_desc).strip() if raw_desc is not None else "") or source_description(text)
    hours = limits.max_runtime_hours
    parent = await asyncio.to_thread(engine.store.get_run, outer[0]) if outer else None
    restrictions = TurnRestrictions.combine((context.turn_restrictions, parent.turn_restrictions if parent else None))
    intent = WorkflowRun(
        run_id=new_workflow_run_id(),
        agent_name=context.agent_name,
        owner_user_id=context.requester_id,
        room_id=durable_conversation_scope(context.execution_identity),
        thread_root_event_id=context.execution_identity.resolved_thread_id,
        execution_identity=serialize_tool_execution_identity(context.execution_identity),
        # The tools a narrowed agent was left with are the run's, whatever its agent has, and a run inside a
        # run has no more than that run.
        persona=ceiling(context, parent.persona if parent else None),
        # Kept whole: a frame that shows them shortens them.
        title=str(title) if title else None,
        description=description,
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
        turn_restrictions=restrictions.derived(),
        # The agents the run runs are subagents of the one that starts it, one level below it. A script that
        # starts a run is no agent: its run's agents are as deep as its own.
        depth=child.child.depth if (child := running_child_run()) is not None else parent.depth if parent else 0,
    )
    store = engine.store

    def take_back(reserved: tuple[WorkflowRun, bool]) -> None:
        if reserved[1]:
            store.delete_intent(reserved[0].run_id, origin, 0)

    # On a thread, where it waits for the store's writer. A call cancelled meanwhile takes back the intent it
    # wrote; the engine keeps an inline caller's cancellation away from here and ends the run itself.
    reserve = partial(store.reserve_run, intent, max_active=limits.max_concurrent_runs)
    run, created = await run_blocking_or_compensate(reserve, take_back)
    if created:
        if outer is not None:
            await engine.nest(run)
        engine.bind_run_budget(run, budget, standalone=standalone)
    elif run.owner == origin:
        await engine.ensure_run_budget(run, budget=budget, standalone=standalone)
    return run


def preflight_source(raw: bytes) -> str:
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


def validate_max_concurrent(value: object) -> int:
    """Return the requested workflow concurrency, before applying the operator's ceiling."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = "max_concurrent must be a whole number of at least 1."
        raise WorkflowRunStoreError(msg)
    return value


def workflow_limits(context: ToolExecutionContext, agent_name: str) -> WorkflowLimits:
    """Return the limits the agent's `workflow` entry sets now, for a run that goes on with no call of the toolkit."""
    entries = authored_tool_entries(context.config, agent_name)
    overrides = next((entry.tool_config_overrides for entry in entries if entry.name == "workflow"), None)
    target = context.worker_target()
    allowed = context.config.get_worker_grantable_credentials() if target.worker_scope is not None else None
    settings = resolve_tool_settings(
        "workflow",
        context.runtime_paths,
        tools=context.plugins.tools,
        worker_target=target,
        allowed_shared_services=allowed,
        tool_config_overrides=overrides,
    )
    names = {limit.name for limit in fields(WorkflowLimits)}
    limits: dict[str, Any] = {name: value for name, value in settings.values.items() if name in names}
    return WorkflowLimits(**limits)
