"""The per-turn proposal surface, from serial hook dispatch to the model and mode that run."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.agent_modes import resolve_agent_mode_override
from mindroom.commands.mode_commands import handle_mode_command
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.models import ModelConfig, ModelPricing, ReasoningConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.hooks import (
    EVENT_TURN_ENDED,
    EVENT_TURN_RESOLVE_PLAN,
    HookRegistry,
    TurnPlan,
    TurnPlanContext,
    TurnPromptCacheEstimate,
    emit_turn_plan,
    hook,
)
from mindroom.llm.prompt_cache import PromptCacheStatus
from mindroom.room_model_policy import (
    RoomModelPolicy,
    active_lock_policy,
    enforce_active_model_allowed,
    strict_outbound_ai_scope,
)
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.thread_models import resolve_thread_model_override
from mindroom.turn_model import TurnModel
from mindroom.turn_plan import resolve_turn_plan
from tests.bot_helpers import _hook_plugin
from tests.conftest import test_runtime_paths
from tests.fakes.scripted_model import Await, answer
from tests.response_runner_helpers import _config, _envelope, _plain_request, _target, streamed_answer
from tests.test_reply_endings_characterization import _turn
from tests.test_turn_lifecycle_events import _publish_hooks

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks import TurnLifecycleContext
    from mindroom.response_turn import ResponseTurnContext


@pytest.mark.parametrize("scope", ["room", "service"])
def test_plan_hook_requires_agent_scope(scope: str) -> None:
    """Room and service hooks cannot propose a plan for an agent turn."""
    with pytest.raises(ValueError, match="only supports scope='agent'"):
        hook(EVENT_TURN_RESOLVE_PLAN, scope=scope)


def test_legacy_router_filter_cannot_compile_a_room_plan_hook() -> None:
    """A router-filtered plan is not converted into a room-scoped hook."""

    @hook(EVENT_TURN_RESOLVE_PLAN, agents=(ROUTER_AGENT_NAME,))
    async def propose(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan()

    registry = HookRegistry.from_plugins([_hook_plugin("planner", [propose])])
    assert registry.hooks_for(EVENT_TURN_RESOLVE_PLAN) == ()


def _context(tmp_path: Path) -> TurnPlanContext:
    target = _target()
    return TurnPlanContext(
        EVENT_TURN_RESOLVE_PLAN,
        _config(tmp_path),
        test_runtime_paths(tmp_path),
        "correlation",
        envelope=_envelope(target),
        agent_name="general",
        session_id=target.session_id,
        prompt="hello",
        has_media=False,
        default_model_name="default",
        model_source="agent",
        model_locked=False,
        default_agent_mode="standard",
        mode_locked=False,
        available_models=("default",),
        available_tools=(),
        minimal_mode_available=False,
        prompt_cache_idle_estimate=TurnPromptCacheEstimate(PromptCacheStatus.UNKNOWN, "missing_timestamp"),
    )


@pytest.mark.asyncio
async def test_first_valid_whole_plan_wins_in_registry_order(tmp_path: Path) -> None:
    """Exceptions, exhausted deadlines, bad JSON and wrong return types cannot prevent a later hook from planning."""
    seen: list[str] = []
    metadata = {"label": ["first"]}

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=1)
    async def fails(_ctx: TurnPlanContext) -> None:
        seen.append("fails")
        msg = "failed hook"
        raise RuntimeError(msg)

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=2, timeout_ms=5)
    async def times_out(_ctx: TurnPlanContext) -> None:
        seen.append("times_out")
        await asyncio.Event().wait()

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=3)
    async def wrong_type(_ctx: TurnPlanContext) -> object:
        seen.append("wrong_type")
        return {"model_name": "never"}

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=4)
    async def non_json(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(routing_metadata={"bad": float("nan")})

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=5)
    async def too_large(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(routing_metadata={"bad": "oversized" * 1024})

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=6, agents=("other",))
    async def wrong_agent(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("a planner for another agent ran")

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=6, rooms=("!other:localhost",))
    async def wrong_room(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("a planner for another room ran")

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=10)
    async def winner(ctx: TurnPlanContext) -> TurnPlan:
        seen.append(ctx.plugin_name)
        return TurnPlan(model_name="default", routing_metadata=metadata)

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=10)
    async def ignored(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("later hooks must not supply missing proposal fields")

    registry = HookRegistry.from_plugins(
        [
            _hook_plugin("winning", [winner]),
            _hook_plugin("ignored", [ignored]),
            _hook_plugin(
                "failed",
                [
                    too_large,
                    wrong_room,
                    fails,
                    wrong_type,
                    times_out,
                    non_json,
                    wrong_agent,
                ],
            ),
        ],
    )
    result = await emit_turn_plan(registry, _context(tmp_path))
    metadata["label"].append("mutated")
    assert seen == ["fails", "times_out", "wrong_type", "winning"]
    assert result == (TurnPlan(model_name="default", routing_metadata={"label": ["first"]}), "winning")


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["unknown", "default@unsupported"])
async def test_bad_model_proposal_does_not_claim_the_turn(tmp_path: Path, invalid: str) -> None:
    """Unknown aliases and unsupported effort levels cannot beat a supported model reference."""
    context = _context(tmp_path)
    context.config.models["default"].reasoning = ReasoningConfig(levels=["low", "high"], default="low")

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=1)
    async def first(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name=invalid)

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=2)
    async def second(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name="default@high")

    registry = HookRegistry.from_plugins([_hook_plugin("invalid", [first]), _hook_plugin("valid", [second])])
    assert await emit_turn_plan(registry, context) == (TurnPlan(model_name="default@high"), "valid")


@pytest.mark.asyncio
async def test_planning_preserves_cancellation(tmp_path: Path) -> None:
    """Task cancellation stops planning instead of falling through to another plugin."""

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=1)
    async def cancelled(_ctx: TurnPlanContext) -> None:
        raise asyncio.CancelledError

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def later(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("planning must stop on cancellation")

    with pytest.raises(asyncio.CancelledError):
        await emit_turn_plan(HookRegistry.from_plugins([_hook_plugin("plan", [cancelled, later])]), _context(tmp_path))


@pytest.mark.asyncio
async def test_nested_planning_is_bounded(tmp_path: Path) -> None:
    """Nested planner emissions have the same depth limit as other hooks."""
    calls = 0

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def nested(ctx: TurnPlanContext) -> None:
        nonlocal calls
        calls += 1
        assert await emit_turn_plan(registry, ctx) is None

    registry = HookRegistry.from_plugins([_hook_plugin("nested", [nested])])
    assert await emit_turn_plan(registry, _context(tmp_path)) is None
    assert calls == 3


@pytest.mark.asyncio
async def test_a_plan_changes_only_this_turn_and_reports_namespaced_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proposed model runs, the cold-cache selector cannot pin over it, and opaque metadata never reaches chat."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"chosen": [answer("New reply.")]})
    bot = turn.bot
    bot.config.models["chosen"] = ModelConfig(provider="openai", id="alternative")
    target = _target(thread_id="$root")
    plans: list[TurnPlanContext] = []
    ended: list[TurnLifecycleContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN, agents=("general",))
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(model_name="chosen", routing_metadata={"details": ["opaque-marker"]})

    @hook(EVENT_TURN_ENDED)
    async def observe(ctx: TurnLifecycleContext) -> None:
        ended.append(ctx)

    _publish_hooks(bot, [plan, observe])
    with patch.object(turn.runner, "_cold_cache_model", new_callable=AsyncMock) as cold_cache:
        await turn.runner.generate_response(_plain_request(target))
    cold_cache.assert_not_awaited()
    [context] = plans
    assert (context.agent_name, context.prompt, context.session_id) == ("general", "hello", target.session_id)
    assert (context.default_model_name, context.model_source, context.model_locked) == ("default", "agent", False)
    assert "chosen" in context.available_models
    assert context.prompt_cache_idle_estimate.status in tuple(PromptCacheStatus)
    [end] = ended
    assert end.routing_metadata == {"turn-events": {"details": ["opaque-marker"]}}
    assert end.turn_id == context.turn_id
    assert end.run is not None
    assert end.run.model_name == "chosen"
    assert not resolve_thread_model_override(bot.runtime_paths, "$root", config=bot.config).active
    assert "opaque-marker" not in str(turn.homeserver.writes)
    assert "opaque-marker" not in str(turn.models["chosen"].requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("narrow_during_hook", [False, True], ids=["already-locked", "lock-narrows"])
async def test_turn_redirects_a_forbidden_planned_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    narrow_during_hook: bool,
) -> None:
    """Both planning and outbound inference respect the lock, even if the hook saw a broader one."""
    target = _target(thread_id="$root")
    selected_policies: list[RoomModelPolicy | None] = []

    async def check_outbound() -> None:
        enforce_active_model_allowed("allowed", subsystem="planned reply")
        selected_policies.append(active_lock_policy())

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"allowed": [[Await(check_outbound), *answer("Allowed reply.")]], "chosen": []},
    )
    config = turn.bot.config
    config.models["allowed"] = ModelConfig(provider="openai", id="allowed-model")
    config.models["chosen"] = ModelConfig(provider="openai", id="chosen-model")
    initial_models = ("allowed", "chosen") if narrow_during_hook else ("allowed",)
    config.room_allowed_models[target.room_id] = list(initial_models)
    plans: list[TurnPlanContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        assert active_lock_policy() == RoomModelPolicy(target.room_id, initial_models)
        plans.append(ctx)
        config.room_allowed_models[target.room_id] = ["allowed"]
        return TurnPlan(model_name="chosen")

    _publish_hooks(turn.bot, [plan])
    with strict_outbound_ai_scope():
        await turn.runner.generate_response(_plain_request(target))
    [ctx] = plans
    assert (ctx.default_model_name, ctx.model_locked, ctx.available_models) == ("allowed", False, initial_models)
    assert selected_policies == [RoomModelPolicy(target.room_id, ("allowed",))]
    assert not turn.models["chosen"].requests
    assert "Allowed reply." in turn.homeserver.bodies


@pytest.mark.asyncio
@pytest.mark.parametrize("planned_model", ["local", "default"], ids=["unpriced", "still-over-budget"])
async def test_placeholder_budget_does_not_preempt_turn_planning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planned_model: str,
) -> None:
    """The planner can avoid a forbidden budget fallback, but its proposal still gets budgeted."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"local": [answer("Local reply.")], "default": [], "fallback": []},
    )
    config = turn.bot.config
    config.models["default"].pricing = ModelPricing(input=5, output=30)
    config.models["local"] = ModelConfig(provider="openai", id="local-model")
    config.models["fallback"] = ModelConfig(provider="openai", id="fallback-model")
    config.budgets = BudgetsConfig(fallback_model="fallback", monthly_limit_usd=0)
    target = _target()
    config.room_allowed_models[target.room_id] = ["default", "local"]
    defaults: list[str] = []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        defaults.append(ctx.default_model_name)
        return TurnPlan(model_name=planned_model)

    _publish_hooks(turn.bot, [plan])
    with strict_outbound_ai_scope():
        await turn.runner.generate_response(_plain_request(target))
    assert defaults == ["default"]
    assert not turn.models["default"].requests
    assert not turn.models["fallback"].requests
    if planned_model == "local":
        assert "Local reply." in turn.homeserver.bodies
    else:
        assert not turn.models["local"].requests
        assert any("Budget fallback model" in body for body in turn.homeserver.bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_cheap", [False, True], ids=["skip-judge", "scope-judge"])
async def test_mode_only_plan_rechecks_room_lock_before_cold_cache_judgment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_cheap: bool,
) -> None:
    """A mode-only hook can narrow the scope of a cold-cache judgment or disallow it entirely."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Allowed reply.")]})
    config = turn.bot.config
    config.models["cheap"] = ModelConfig(
        provider="openai",
        id="cheap-model",
        context_window=config.get_model_context_window("default"),
    )
    config.agents["general"].cheap_model = "cheap"
    config.defaults.cold_cache = ColdCacheConfig()
    target = _target(thread_id="$root")
    config.room_allowed_models[target.room_id] = ["default", "cheap", "writer-model"]
    allowed = ("default", "cheap") if allow_cheap else ("default",)
    judgment_policies: list[RoomModelPolicy | None] = []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(_ctx: TurnPlanContext) -> TurnPlan:
        config.room_allowed_models[target.room_id] = list(allowed)
        return TurnPlan(agent_mode="standard")

    async def judge(*_args: object, **_kwargs: object) -> str:
        judgment_policies.append(active_lock_policy())
        return "default"

    _publish_hooks(turn.bot, [plan])
    with strict_outbound_ai_scope(), patch("mindroom.response_runner.select_cold_cache_model", new=judge):
        await turn.runner.generate_response(_plain_request(target))
    assert judgment_policies == ([RoomModelPolicy(target.room_id, allowed)] if allow_cheap else [])
    assert "Allowed reply." in turn.homeserver.bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "available", "expected"),
    [(None, True, "minimal"), (None, False, "standard"), ("standard", True, "standard"), ("reset", True, "minimal")],
)
async def test_planned_mode_is_clamped_and_never_persists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str | None,
    available: bool,
    expected: str,
) -> None:
    """Explicit choices and the minimal-mode preflight limit the proposal without saving it."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={})
    bot, runner = turn.bot, turn.runner
    bot.config.agents[bot.agent_name].thread_mode = "thread"
    target = _target(thread_id="$root")
    request = _plain_request(target)
    identity = runner.deps.tool_runtime.build_execution_identity(target=target, user_id=request.user_id)
    state_root = resolve_agent_storage(bot.agent_name, bot.config, bot.runtime_paths, identity).state_root
    if action is not None:
        command = {
            "config": bot.config,
            "runtime_paths": bot.runtime_paths,
            "target": target,
            "requester_id": request.response_envelope.requester_id,
            "membership_index": bot.orchestrator.agent_reply_memberships,
        }
        assert "uses `standard`" in handle_mode_command("general standard", **command)
        if action == "reset":
            assert "uses `standard`" in handle_mode_command("general reset", **command)

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        assert ctx.mode_locked is (action == "standard")
        assert ctx.default_agent_mode == "standard"
        assert ctx.minimal_mode_available is available
        assert ctx.model_locked
        assert ctx.model_source == "explicit"
        return TurnPlan(model_name="other", agent_mode="minimal")

    modes: list[str] = []

    async def respond(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        modes.append(ctx.agent_mode)
        assert ctx.active_model_name == "default"
        return "Reply."

    bot.config.models["other"] = ModelConfig(provider="openai", id="alternative")
    _publish_hooks(bot, [plan])
    with (
        patch("mindroom.turn_plan.minimal_mode_problems", return_value=[] if available else ["No shell"]),
        patch("mindroom.response_runner.stream_agent_response", streamed_answer(respond)),
    ):
        await runner.generate_response(replace(request, scheduled_model="default"))
    assert modes == [expected]
    assert resolve_agent_mode_override(bot.runtime_paths, state_root, bot.agent_name, target.session_id) == (
        "standard" if action == "standard" else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", ["no-listener", "explicit-rerun", "contact"])
async def test_skipped_planners_do_not_load_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip: str,
) -> None:
    """Ineligible requests do not consult the cache or agent mode preflight."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={})
    request = _plain_request(_target())

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("ineligible turn ran a planner")

    if skip != "no-listener":
        _publish_hooks(turn.bot, [plan])
    if skip == "explicit-rerun":
        request = replace(request, rerun_of_event_id="$reply", scheduled_model="default")
    if skip == "contact":
        request = replace(request, contact=(object(), "a"))
    runner = turn.runner
    identity = runner.deps.tool_runtime.build_execution_identity(
        target=request.response_envelope.target,
        user_id=request.user_id,
    )
    with patch("mindroom.turn_plan.minimal_mode_problems") as preflight:
        assert await resolve_turn_plan(
            runner.deps.tool_runtime,
            request,
            TurnModel("default", "default", None, False),
            identity,
        ) == (
            None,
            None,
            None,
        )
    preflight.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("preflight", ["minimal_mode_problems", "resolve_agent_tools"])
async def test_planner_context_failures_do_not_fail_the_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preflight: str,
) -> None:
    """A broken planning-only collaborator still leaves the ordinary model path usable."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Vanilla reply.")]})

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def do_not_plan(_ctx: TurnPlanContext) -> TurnPlan:
        pytest.fail("planning should not run without a complete context")

    _publish_hooks(turn.bot, [do_not_plan])
    with patch(f"mindroom.turn_plan.{preflight}", side_effect=ValueError("missing prerequisite")):
        await turn.runner.generate_response(_plain_request(_target()))
    assert "Vanilla reply." in turn.homeserver.bodies
