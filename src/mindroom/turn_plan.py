"""Build a planner's view of an admitted turn and constrain its proposal to that turn."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import TYPE_CHECKING

from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_modes import resolve_agent_mode_override
from mindroom.hooks.context import TurnPlanContext, TurnPromptCacheEstimate
from mindroom.hooks.execution import emit_turn_plan
from mindroom.hooks.types import EVENT_TURN_RESOLVE_PLAN, TurnPlan
from mindroom.judgment.cold_cache import idle_seconds_before_turn
from mindroom.llm.prompt_cache import assess_idle_prompt_cache
from mindroom.providers.identity import session_warm_key
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.reply_turn.request import correlation_id_for_request
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.plugins import config_plugins
from mindroom.workflow_runs.saved import list_saved
from mindroom.workflow_runs.start import require_workflow_placement, workflow_jobs_enabled

if TYPE_CHECKING:
    from mindroom.participation import ParticipationGate
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.tool_system.runtime_context import ToolRuntimeSupport
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_model import TurnModel

__all__ = ["has_turn_planners", "resolve_turn_plan"]


def _context(
    runtime: ToolRuntimeSupport,
    request: ResponseRequest,
    model: TurnModel,
    identity: ToolExecutionIdentity,
    allow_workflows: bool,
) -> TurnPlanContext:
    hooks = runtime.hook_context
    config, paths, agent = runtime.runtime.config, runtime.runtime_paths, runtime.agent_name
    session_id = request.response_envelope.target.session_id
    storage = resolve_agent_storage(agent, config, paths, identity)
    mode = resolve_agent_mode_override(paths, storage.state_root, agent, session_id)
    now = time.time()
    configured = config.models.get(model.model_name)
    idle = idle_seconds_before_turn(
        request.thread_history,
        agent_user_id=runtime.matrix_id.full_id,
        source_event_ids=request.sources.logical_source_event_ids,
        now=now,
        session_key=(
            session_warm_key(
                storage.session_state_root,
                agent,
                session_id,
                configured,
                model_name=model.model_name,
                runtime_paths=paths,
            )
            if configured is not None
            else None
        ),
    )
    cache = assess_idle_prompt_cache(
        configured_prompt_cache_policy(configured) if configured is not None else None,
        last_touched_at=now - idle if idle is not None else None,
        now=now,
    )
    no_tools = request.response_envelope.origin.restrictions.no_tools
    tools = () if no_tools else resolve_agent_tools(config, agent, config_plugins(config, paths).tools).tool_names
    rerun = request.rerun_of_event_id is not None
    pinned = model.overridden or mode is not None
    ordinary = not (request.edit_regeneration or request.has_media or rerun or request.quiet)
    workflows = ()
    if allow_workflows and ordinary and not pinned and "workflow" in tools and workflow_jobs_enabled(config, paths):
        with suppress(OSError, ValueError):
            require_workflow_placement(config, paths)
            workflows = tuple(item.name for item in list_saved(storage.workspace(config, paths).root))
    return TurnPlanContext(
        **hooks.base_kwargs(EVENT_TURN_RESOLVE_PLAN, correlation_id_for_request(request)),
        turn_id=request.turn_id,
        envelope=request.response_envelope,
        agent_name=agent,
        session_id=session_id,
        prompt=request.prompt,
        has_media=request.has_media,
        default_model_name=model.model_name,
        model_source=model.source,
        model_locked=model.overridden,
        default_agent_mode=mode or "standard",
        mode_locked=mode is not None,
        available_models=tuple(config.models),
        available_tools=tools,
        minimal_mode_available=not no_tools and not minimal_mode_problems(config, paths, agent, identity),
        prompt_cache_idle_estimate=TurnPromptCacheEstimate(cache.status, cache.reason, idle),
        is_regeneration=request.edit_regeneration,
        is_rerun=rerun,
        rerun_of_event_id=request.rerun_of_event_id,
        available_workflows=workflows,
    )


def has_turn_planners(runtime: ToolRuntimeSupport) -> bool:
    """Whether a planner can choose the lead model, or choose not to run one."""
    return runtime.hook_context.registry.has_hooks(EVENT_TURN_RESOLVE_PLAN)


async def resolve_turn_plan(
    runtime: ToolRuntimeSupport,
    request: ResponseRequest,
    model: TurnModel,
    identity: ToolExecutionIdentity,
    *,
    participation: ParticipationGate | None = None,
    replay: bool = False,
) -> TurnPlan | None:
    """Ask eligible plugins for the first valid plan; never persist their model or mode."""
    hooks = runtime.hook_context
    if (
        request.contact is not None
        or (request.rerun_of_event_id is not None and request.scheduled_model is not None)
        or not has_turn_planners(runtime)
    ):
        return None
    allow_workflows = (
        not request.requires_model_loop and not replay and (participation is None or participation.approved)
    )
    try:
        context = await asyncio.to_thread(_context, runtime, request, model, identity, allow_workflows)
    except Exception:
        hooks.logger.exception("Turn plan context unavailable", turn_id=request.turn_id)
        return None
    emitted = await emit_turn_plan(hooks.registry, context)
    if emitted is None:
        return None
    plan, plugin = emitted
    mode = None if context.mode_locked else plan.agent_mode
    if mode == "minimal" and not context.minimal_mode_available:
        hooks.logger.warning("Ignoring unavailable planned agent mode", plugin_name=plugin)
        mode = None
    model_name = None if context.model_locked else plan.model_name
    return TurnPlan(model_name, mode, {plugin: plan.routing_metadata}, plan.workflow)
