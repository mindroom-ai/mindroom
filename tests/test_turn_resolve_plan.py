"""The per-turn proposal surface, from serial hook dispatch to the model and mode that run."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.agent_modes import resolve_agent_mode_override, set_agent_mode
from mindroom.commands.mode_commands import handle_mode_command
from mindroom.config.models import ModelConfig, ReasoningConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.hooks.context import TurnPlanContext, TurnPromptCacheEstimate
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit_turn_plan
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TURN_ENDED, EVENT_TURN_RESOLVE_PLAN, TurnPlan, WorkflowPlan
from mindroom.llm.prompt_cache import PromptCacheStatus
from mindroom.owner_run_options import OwnerRun, OwnerRunOption
from mindroom.participation import ParticipationGate
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.script_runs import manager
from mindroom.thread_models import resolve_thread_model_override
from mindroom.turn_model import TurnModel
from mindroom.turn_plan import resolve_turn_plan
from mindroom.turn_record import SourceDisposition
from mindroom.workflow_runs.saved import list_saved, save_source
from tests import test_direct_workflow_reply as direct_reply
from tests.bot_helpers import _hook_plugin
from tests.fakes.scripted_model import answer
from tests.response_runner_helpers import _config, _envelope, _plain_request, _target, streamed_answer
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_reply_endings_characterization import _silent_schedule, _turn
from tests.test_turn_lifecycle_events import _publish_hooks
from tests.test_workflow_direct_accounting import _SOURCE, _planner

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import TurnLifecycleContext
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
        assert (
            await resolve_turn_plan(
                runner.deps.tool_runtime,
                request,
                TurnModel("default", "default", None, False),
                identity,
            )
            is None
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


class _BrokenDict(dict[str, object]):
    def items(self) -> Never:
        msg = "broken snapshot"
        raise RuntimeError(msg)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(TurnPlan(model_name="default", workflow=WorkflowPlan(name="good")), id="model"),
        pytest.param(TurnPlan(agent_mode="standard", workflow=WorkflowPlan(name="good")), id="mode"),
        pytest.param(TurnPlan(workflow=WorkflowPlan(name="unknown")), id="unknown"),
        pytest.param(TurnPlan(workflow=WorkflowPlan(name="good", args={"n": float("nan")})), id="nan"),
        pytest.param(TurnPlan(workflow=WorkflowPlan(name="good", args={"s": "é" * 65536})), id="large"),
        pytest.param(TurnPlan(workflow=WorkflowPlan(name="good", max_cost_usd=0)), id="cost"),
        pytest.param(TurnPlan(routing_metadata=_BrokenDict(value=1)), id="broken-dict"),
    ],
)
async def test_entire_invalid_proposal_falls_through_and_args_are_snapshotted(tmp_path: Path, bad: TurnPlan) -> None:
    """The next planner owns every field; its accepted JSON is detached from the original containers."""
    args = {"nested": [1]}

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=1)
    async def first(_ctx: TurnPlanContext) -> TurnPlan:
        return bad

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=2)
    async def second(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(workflow=WorkflowPlan(name="good", args=args))

    registry = HookRegistry.from_plugins([_hook_plugin("plans", [first, second])])
    accepted = await emit_turn_plan(registry, replace(_context(tmp_path), available_workflows=("good",)))
    args["nested"].append(2)
    assert accepted == (TurnPlan(workflow=WorkflowPlan(name="good", args={"nested": [1]})), "plans")


_MODEL_PLAN = TurnPlan(
    model_name="default",
    agent_mode="standard",
    routing_metadata={"turn-events": {"route": "model"}},
)
_WORKFLOW_PLAN = TurnPlan(
    workflow=WorkflowPlan(name="report", args={"text": "Saved answer"}),
    routing_metadata={"turn-events": {}},
)


async def _resolve_workflow_plan(  # noqa: C901 - one gate per test parameter
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
) -> tuple[list[TurnPlanContext], TurnPlan | None]:
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={}, tools=("workflow",))
    config, paths = turn.bot.config, turn.bot.runtime_paths
    config.defaults.allow_shell_without_worker = True
    config.background_tool_jobs.enabled = True

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=200)
    async def fallback(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name="default", agent_mode="standard", routing_metadata={"route": "model"})

    contexts, _ = _planner(turn, fallback)
    runtime = turn.bot.tool_runtime_support
    target = _target()
    request = _plain_request(target)
    identity = runtime.build_execution_identity(target=target, user_id=request.user_id)
    storage = resolve_agent_storage(runtime.agent_name, config, paths, identity)
    save_source(storage.workspace(config, paths, create=True).root, "report", _SOURCE)

    participation = None
    if gate in {"pending", "approved"}:
        participation = ParticipationGate(instructions="Decide.")
        if gate == "approved":
            participation.approve_existing_response()
    elif gate == "mode-pin":
        set_agent_mode(paths, storage.state_root, runtime.agent_name, target.session_id, "standard")
    elif gate == "model-loop":
        request = replace(request, disposition=SourceDisposition.GOAL)
    elif gate == "media":
        request = replace(request, attachment_ids=("attachment",))
    elif gate == "regeneration":
        request = replace(request, edit_regeneration=True)
    elif gate == "rerun":
        request = replace(request, rerun_of_event_id="$earlier")
    elif gate == "contact":
        request = replace(request, contact=(object(), runtime.agent_name))  # type: ignore[arg-type]
    elif gate == "no-report":
        request = _silent_schedule(request)
    elif gate == "fulfilled-owner":
        request = replace(
            request,
            recovered_owner_run=OwnerRun(OwnerRunOption.GOAL, request.owner_run_invocation, True, "Check the report"),
        )
    elif gate == "no-tools":
        request = direct_reply._draft_request(request)
        monkeypatch.setattr("mindroom.turn_plan.resolve_agent_tools", lambda *_: pytest.fail("resolved tools"))
        monkeypatch.setattr("mindroom.turn_plan.minimal_mode_problems", lambda *_: pytest.fail("ran preflight"))

    plan = await resolve_turn_plan(
        runtime,
        request,
        TurnModel("default", "default", None, gate == "model-pin"),
        identity,
        participation=participation,
        replay=gate == "replay",
    )
    return contexts, plan


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gate", "reads", "expected"),
    [
        ("ordinary", 1, _WORKFLOW_PLAN),
        ("approved", 1, _WORKFLOW_PLAN),
        ("replay", 0, _MODEL_PLAN),
        ("pending", 0, _MODEL_PLAN),
        ("model-loop", 0, _MODEL_PLAN),
        ("fulfilled-owner", 0, _MODEL_PLAN),
        ("model-pin", 0, replace(_MODEL_PLAN, model_name=None)),
        ("mode-pin", 0, replace(_MODEL_PLAN, agent_mode=None)),
        ("media", 0, _MODEL_PLAN),
        ("regeneration", 0, _MODEL_PLAN),
        ("rerun", 0, _MODEL_PLAN),
        ("no-report", 0, _MODEL_PLAN),
        ("no-tools", 0, _MODEL_PLAN),
        ("contact", 0, None),
    ],
)
async def test_workflow_discovery_is_lazy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
    reads: int,
    expected: TurnPlan | None,
) -> None:
    """Only eligible turns read saved workflows; otherwise a model plan can still win unless planning is skipped."""
    with patch("mindroom.turn_plan.list_saved", wraps=list_saved) as listing:
        contexts, plan = await _resolve_workflow_plan(tmp_path, monkeypatch, gate)
    assert listing.call_count == reads
    assert plan == expected
    if gate == "contact":
        assert contexts == []
        return
    [context] = contexts
    assert context.available_workflows == (("report",) if reads else ())
    if gate == "no-tools":
        assert context.available_tools == ()
        assert not context.minimal_mode_available


@pytest.mark.asyncio
@pytest.mark.parametrize(("step", "error"), [("require_workflow_placement", ValueError), ("list_saved", OSError)])
async def test_discovery_error_preserves_model_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    error: type[Exception],
) -> None:
    """Unavailable placement or storage removes workflows, not ordinary proposals."""
    with patch(f"mindroom.turn_plan.{step}", side_effect=error) as failed:
        contexts, plan = await _resolve_workflow_plan(tmp_path, monkeypatch, "ordinary")
    failed.assert_called_once()
    [context] = contexts
    assert context.available_workflows == ()
    assert plan == _MODEL_PLAN
