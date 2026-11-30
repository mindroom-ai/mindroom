"""Build a planner's view of an admitted turn and constrain its proposal to that turn."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_modes import resolve_agent_mode_override
from mindroom.hooks import EVENT_TURN_RESOLVE_PLAN, TurnPlanContext, TurnPromptCacheEstimate, emit_turn_plan
from mindroom.judgment.cold_cache import idle_seconds_before_turn
from mindroom.llm.prompt_cache import assess_idle_prompt_cache
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.reply_turn.request import correlation_id_for_request
from mindroom.room_model_policy import active_lock_policy, resolve_room_model_policy, room_model_policy_scope
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from mindroom.agent_modes import AgentMode
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.tool_system.runtime_context import ToolRuntimeSupport
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_model import TurnModel


def _context(
    runtime: ToolRuntimeSupport,
    request: ResponseRequest,
    model: TurnModel,
    identity: ToolExecutionIdentity,
) -> TurnPlanContext:
    hooks = runtime.hook_context
    config, paths, agent = runtime.runtime.config, runtime.runtime_paths, runtime.agent_name
    target = request.response_envelope.target
    state_root = resolve_agent_storage(agent, config, paths, identity).state_root
    mode = resolve_agent_mode_override(paths, state_root, agent, target.session_id)
    now = time.time()
    idle = idle_seconds_before_turn(
        request.thread_history,
        agent_user_id=runtime.matrix_id.full_id,
        source_event_ids=request.sources.logical_source_event_ids,
        now=now,
    )
    configured = config.models.get(model.model_name)
    cache = assess_idle_prompt_cache(
        configured_prompt_cache_policy(configured) if configured is not None else None,
        last_touched_at=now - idle if idle is not None else None,
        now=now,
    )
    policy = active_lock_policy()
    return TurnPlanContext(
        **hooks.base_kwargs(EVENT_TURN_RESOLVE_PLAN, correlation_id_for_request(request)),
        turn_id=request.turn_id,
        envelope=request.response_envelope,
        agent_name=agent,
        session_id=target.session_id,
        prompt=request.prompt,
        has_media=request.has_media,
        default_model_name=model.model_name,
        model_source=model.source,
        model_locked=model.overridden,
        default_agent_mode=mode or "standard",
        mode_locked=mode is not None,
        available_models=tuple(name for name in config.models if policy is None or policy.allows_model(name)),
        available_tools=resolve_agent_tools(config, agent, config_plugins(config, paths).tools).tool_names,
        minimal_mode_available=not minimal_mode_problems(config, paths, agent, identity),
        prompt_cache_idle_estimate=TurnPromptCacheEstimate(cache.status, cache.reason, idle),
        is_regeneration=request.edit_regeneration,
        is_rerun=request.rerun_of_event_id is not None,
        rerun_of_event_id=request.rerun_of_event_id,
    )


async def resolve_turn_plan(
    runtime: ToolRuntimeSupport,
    request: ResponseRequest,
    model: TurnModel,
    identity: ToolExecutionIdentity,
) -> tuple[str | None, AgentMode | None, dict[str, Any] | None]:
    """Ask eligible plugins for the first valid plan; never persist their model or mode."""
    hooks = runtime.hook_context
    registry = hooks.registry
    if (
        request.contact is not None
        or (request.rerun_of_event_id is not None and request.scheduled_model is not None)
        or not registry.has_hooks(EVENT_TURN_RESOLVE_PLAN)
    ):
        return None, None, None
    policy = resolve_room_model_policy(runtime.runtime.config, runtime.runtime_paths, request.room_id)
    with room_model_policy_scope(policy):
        try:
            context = _context(runtime, request, model, identity)
        except Exception:
            hooks.logger.exception("Turn plan context unavailable", turn_id=request.turn_id)
            return None, None, None
        emitted = await emit_turn_plan(registry, context)
    if emitted is None:
        return None, None, None
    plan, plugin = emitted
    mode = None if context.mode_locked else plan.agent_mode
    if mode == "minimal" and not context.minimal_mode_available:
        hooks.logger.warning("Ignoring unavailable planned agent mode", plugin_name=plugin)
        mode = None
    # The runner resolves this proposal again against the current room lock and budget before executing it.
    return None if context.model_locked else plan.model_name, mode, {plugin: plan.routing_metadata}
