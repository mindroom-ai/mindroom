"""The per-turn proposal surface, from serial hook dispatch to the model and mode that run."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Never, cast
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.agent_modes import resolve_agent_mode_override, set_agent_mode
from mindroom.commands.mode_commands import handle_mode_command
from mindroom.config.models import ModelConfig, ReasoningConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import complete_warm_answer, lookup_warm_lease, remember_answer_frame, warm_frame_key
from mindroom.hooks.context import TurnPlanContext, TurnPromptCacheEstimate
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit_turn_plan
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TURN_ENDED, EVENT_TURN_RESOLVE_PLAN, TurnPlan, WorkflowPlan
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import EXTENDED_PROMPT_CACHE, PromptCacheStatus
from mindroom.llm.provider import ModelRequest
from mindroom.llm.request_identity import v2_digest
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.owner_run_options import OwnerRun, OwnerRunOption
from mindroom.participation import ParticipationGate
from mindroom.providers.credentials import prompt_cache_credential_version
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.script_runs import manager
from mindroom.session_storage import agent_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.thread_models import resolve_thread_model_override
from mindroom.turn_model import TurnModel
from mindroom.turn_plan import resolve_turn_plan
from mindroom.workflow_runs.saved import save_source
from tests.bot_helpers import _hook_plugin
from tests.fakes.scripted_model import answer
from tests.response_runner_helpers import _config, _envelope, _plain_request, _target, streamed_answer
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import seed_session
from tests.test_reply_endings_characterization import _silent_schedule, _turn
from tests.test_turn_lifecycle_events import _publish_hooks

if TYPE_CHECKING:
    from pathlib import Path

    import nio

    from mindroom.bot import AgentBot
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.history.warm_frames import WarmCacheLease
    from mindroom.hooks.context import TurnLifecycleContext
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.store import ConversationStore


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


def _seed_expired_thread_root(client: AsyncMock, root_id: str, now: int) -> int:
    """Seed the root that the locked turn reads from the existing Matrix client fake."""
    reply_time = now - int(EXTENDED_PROMPT_CACHE.cold_ttl_seconds) - 60
    default_lookup = client.room_get_event.side_effect
    assert callable(default_lookup)

    def lookup_event(room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        response = default_lookup(room_id, event_id)
        if event_id == root_id:
            response.event.server_timestamp = reply_time * 1000
            response.event.source["origin_server_ts"] = response.event.server_timestamp
        return response

    client.room_get_event.side_effect = lookup_event
    return reply_time


def _seed_confirmed_warm_answer(bot: AgentBot, store: ConversationStore, reply_time: int, now: int) -> WarmCacheLease:
    scope = HistoryScope("agent", bot.agent_name)
    key = warm_frame_key(store.identity_key, scope, "$root")
    version = prompt_cache_credential_version("default", bot.config.models["default"], bot.runtime_paths)
    assert version is not None
    answer_message = Message(
        role="assistant",
        content="Earlier reply",
        created_at=reply_time,
        meta=MessageMeta(request_identity=v2_digest("prefix"), cache_routing=v2_digest("route")),
    )
    record = RunRecord(
        run_id="original",
        session_id="$root",
        created_at=reply_time,
        status=RunStatus.completed,
        metadata={MATRIX_EVENT_ID_METADATA_KEY: "$root"},
        messages=[answer_message],
    )
    seed_session(store, ConversationSession(session_id="$root", kind="agent", owner_id=bot.agent_name, runs=[record]))
    saved = store.load_session("$root")
    assert saved is not None
    (stored,) = saved.runs
    answer_message = stored.messages[-1]
    remember_answer_frame(
        key,
        stored.run_id,
        ModelRequest(messages=()),
        answer_message,
        bot._hook_registry_state,
        version,
    )
    complete_warm_answer(key, stored)
    lease = lookup_warm_lease(key, answer_message)
    assert lease is not None
    lease.touch = (now - 10, now - 10)
    return lease


@pytest.mark.asyncio
async def test_a_plan_changes_only_this_turn_and_reports_namespaced_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    """The proposed model runs, the cold-cache selector cannot pin over it, and opaque metadata never reaches chat."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"chosen": [answer("New reply.")]})
    bot = turn.bot
    bot.config.models["default"] = ModelConfig(provider="anthropic", id="claude-sonnet-5-5")
    bot.config.models["chosen"] = ModelConfig(provider="openai", id="alternative")
    target = _target(thread_id="$root")
    request = _plain_request(target)
    identity = turn.runner.deps.tool_runtime.build_execution_identity(target=target, user_id=request.user_id)
    monkeypatch.setattr(agent_storage, "session_database_settings", lambda *_args: conversation_database)
    store = create_scope_session_storage(
        scope=HistoryScope("agent", bot.agent_name),
        config=bot.config,
        runtime_paths=bot.runtime_paths,
        execution_identity=identity,
    )
    assert store.is_postgres == (conversation_database.backend == "postgres")
    now = int(time.time())
    reply_time = _seed_expired_thread_root(cast("AsyncMock", bot.client), "$root", now)
    lease = _seed_confirmed_warm_answer(bot, store, reply_time, now)
    plans: list[TurnPlanContext] = []
    ended: list[TurnLifecycleContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN, agents=("general",))
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        assert lease.is_current()
        assert lease.touch == (now - 10, now - 10)
        plans.append(ctx)
        return TurnPlan(model_name="chosen", routing_metadata={"details": ["opaque-marker"]})

    @hook(EVENT_TURN_ENDED)
    async def observe(ctx: TurnLifecycleContext) -> None:
        ended.append(ctx)

    _publish_hooks(bot, [plan, observe])
    with patch.object(turn.runner, "_cold_cache_model", new_callable=AsyncMock) as cold_cache:
        before = time.time()
        await turn.runner.generate_response(request)
        after = time.time()
    cold_cache.assert_not_awaited()
    [context] = plans
    assert (context.agent_name, context.prompt, context.session_id) == ("general", "hello", target.session_id)
    assert (context.default_model_name, context.model_source, context.model_locked) == ("default", "agent", False)
    assert "chosen" in context.available_models
    assert context.prompt_cache_idle_estimate.status is PromptCacheStatus.COLD
    idle = context.prompt_cache_idle_estimate.idle_seconds
    assert idle is not None
    assert before - reply_time <= idle <= after - reply_time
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gate",
    ["model", "mode", "media", "edit", "rerun", "contact", "quiet", "participation", "fulfilled_owner", "eligible"],
)
async def test_ineligible_turn_does_not_discover_or_accept_workflow(  # noqa: C901 - one gate per test parameter
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
) -> None:
    """Workflow plans never bypass explicit pins, lose media, or replay side effects on an edit or rerun."""
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={}, tools=("workflow",))
    turn.bot.config.defaults.allow_shell_without_worker = True
    turn.bot.config.background_tool_jobs.enabled = True
    plan_contexts: list[TurnPlanContext] = []

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=100)
    async def first(ctx: TurnPlanContext) -> TurnPlan:
        plan_contexts.append(ctx)
        return TurnPlan(workflow=WorkflowPlan(name="report"))

    @hook(EVENT_TURN_RESOLVE_PLAN, priority=200)
    async def second(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(model_name="default", routing_metadata={"normal": True})

    _publish_hooks(turn.bot, [first, second])
    runtime = turn.runner.deps.tool_runtime
    request = _plain_request(_target())
    target = request.response_envelope.target
    identity = runtime.build_execution_identity(target=target, user_id=request.user_id)
    config, paths = turn.bot.config, turn.bot.runtime_paths
    storage = resolve_agent_storage("general", config, paths, identity)
    save_source(storage.workspace(config, paths, create=True).root, "report", "def main(args): return 'done'")
    if gate == "mode":
        set_agent_mode(paths, storage.state_root, "general", request.response_envelope.target.session_id, "standard")
    elif gate == "media":
        request = replace(request, attachment_ids=["attachment"])
    elif gate == "edit":
        request = replace(request, edit_regeneration=True)
    elif gate == "rerun":
        request = replace(request, rerun_of_event_id="$earlier")
    elif gate == "contact":
        request = replace(request, contact=(object(), "general"))  # type: ignore[arg-type]
    elif gate == "quiet":
        request = _silent_schedule(request)
    elif gate == "fulfilled_owner":
        request = replace(
            request,
            recovered_owner_run=OwnerRun(OwnerRunOption.GOAL, request.owner_run_invocation, True, "Check the report"),
        )
    participation = ParticipationGate(instructions="Decide.") if gate == "participation" else None
    plan = await resolve_turn_plan(
        runtime,
        request,
        TurnModel("default", "default", None, gate == "model"),
        identity,
        participation=participation,
    )
    if gate == "contact":
        assert plan is None
        assert plan_contexts == []
        return
    assert plan is not None
    expected = WorkflowPlan(name="report") if gate == "eligible" else None
    assert plan.workflow == expected
    assert [ctx.available_workflows for ctx in plan_contexts] == [("report",) if expected else ()]
    assert plan.routing_metadata == {"turn-events": {} if expected else {"normal": True}}
