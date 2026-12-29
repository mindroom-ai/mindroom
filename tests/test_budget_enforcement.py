"""Over-budget requesters' replies use the configured fallback model."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import nio
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from mindroom.ai import TurnResult
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.budgets.monitor import BudgetMonitor, budget_allows_model_fallback
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, RouterConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.cost import receive_subagent_cost
from mindroom.delegation.lifecycle import note_child_run_id, prepare_child_turn
from mindroom.execution_preparation import PreparedExecutionContext
from mindroom.final_delivery import Cancelled, Completed, Failed, FailureCause, FinalDeliveryOutcome, Owed, TurnEnding
from mindroom.history.request_messages import TurnMessages
from mindroom.history.types import PreparedHistoryState
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_MESSAGE_BEFORE_RESPONSE
from mindroom.llm.errors import QUOTA_EXHAUSTED, CodexIncludedUsageExhausted, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, TextDelta, TurnCompleted, complete
from mindroom.llm.usage import ProviderCall
from mindroom.memory.functions import MemoryPromptParts
from mindroom.post_response_effects import PostResponseEffectsDeps, ResponseOutcome, apply_post_response_effects
from mindroom.providers import registry as provider_registry
from mindroom.providers.identity import model_identity
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from mindroom.turn_model import TeamTurnModelSelection
from tests.api.conftest import publish_api_config
from tests.approval_continuation_helpers import approval_continuation
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.budget_helpers import budget_monitor_with_spend, set_month_spend
from tests.delegation_helpers import default_delegation_executor
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.identity_helpers import persist_entity_accounts
from tests.providers.golden_support import pipeline_provider
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request, _target
from tests.runtime_fakes import bind_test_embedded_runtime, openai_compat_app
from tests.scripted_agent_helpers import PROBE_TOOL, raising, registered_probe_tools
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import completed_ai_response_mock, install_model_providers, patch_response_runner_module
from tests.teams.squad import built_team, team_spec
from tests.test_delegate_tools import _delegate_runtime_context, _make_config, _runtime_paths

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from starlette.types import Message as ASGIMessage
    from starlette.types import Receive, Scope, Send

    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import BeforeResponseContext
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.teams.members import BuiltTeam

_ALICE = "@alice:localhost"


def _budget(config: Config, *, monthly_limit_usd: float | None = 0) -> None:
    """Price the agent's model and cap every requester at ``monthly_limit_usd``."""
    config.models["default"].pricing = ModelPricing(input=5, output=30)
    config.models["luna"] = ModelConfig(
        provider="openai",
        id="gpt-6-luna",
        pricing=ModelPricing(input=0.2, output=1.25),
    )
    config.budgets = BudgetsConfig(fallback_model="luna", monthly_limit_usd=monthly_limit_usd)


@pytest.mark.asyncio
async def test_agent_reply_uses_fallback_for_over_budget_requester(tmp_path: Path) -> None:
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    _budget(coordinator.deps.runtime.config)

    runtime = await coordinator.prepare_response_runtime(_plain_request(_target()), show_tool_calls=True)

    assert runtime.active_model_name == "luna"


@pytest.mark.asyncio
async def test_agent_reply_keeps_its_model_within_budget(tmp_path: Path) -> None:
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    _budget(coordinator.deps.runtime.config, monthly_limit_usd=None)

    runtime = await coordinator.prepare_response_runtime(_plain_request(_target()), show_tool_calls=True)

    assert runtime.active_model_name == "default"


@pytest.mark.asyncio
async def test_scheduled_model_is_budgeted_too(tmp_path: Path) -> None:
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    config = coordinator.deps.runtime.config
    _budget(config)
    config.models["large"] = ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=5, output=30))

    runtime = await coordinator.prepare_response_runtime(
        replace(_plain_request(_target()), scheduled_model="large"),
        show_tool_calls=True,
    )

    assert runtime.active_model_name == "luna"


def _with_interrupted_call(model: ScriptedModel) -> ScriptedModel:
    async def interrupted() -> None:
        sink = model.requests[-1].provider_call_sink
        assert sink is not None
        sink.record(
            ProviderCall(
                provider_attempt_id="interrupted-attempt",
                provider=model.identity.provider,
                model_id=model.identity.id,
                run_id=sink.run_id,
                started_at=datetime.now(UTC).timestamp(),
                duration_ms=100,
                outcome="interrupted",
            ),
        )

    model.turns[0] = [Await(interrupted), *model.turns[0]]
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "usage_kind",
    ["priced", "partial", "unpriced", "unknown-child", "priced-before-generation", "repriced-after-delivery"],
)
async def test_a_completed_reply_adds_its_cost_for_its_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    usage_kind: str,
) -> None:
    bot = _bot(tmp_path)
    coordinator = unwrap_extracted_collaborator(bot._response_runner)
    config = coordinator.deps.runtime.config
    _budget(config, monthly_limit_usd=None)
    assert bot.client is not None
    bot.client.room_send.return_value = nio.RoomSendResponse(event_id="$response", room_id="!room:localhost")
    monitor = BudgetMonitor(
        runtime_paths=coordinator.deps.runtime_paths,
        config_provider=lambda: bot.orchestrator.config,
    )
    set_month_spend(monitor, {})
    monkeypatch.setattr(bot.orchestrator, "_budgets", monitor)
    if usage_kind in {"unpriced", "priced-before-generation"}:
        config.models["default"].pricing = None
    if usage_kind == "priced-before-generation":
        published_config = config.model_copy(deep=True)
        _budget(published_config, monthly_limit_usd=None)

        async def publish_before_generation(ctx: ResponseTurnContext) -> ResponseTurnContext:
            monkeypatch.setattr(bot.orchestrator, "config", published_config)
            return ctx

        monkeypatch.setattr(coordinator, "_with_room_activity", publish_before_generation)
    elif usage_kind == "repriced-after-delivery":
        repriced_config = config.model_copy(deep=True)
        repriced_config.models["default"].pricing = ModelPricing(input=50, output=30)

        async def publish_after_delivery(**_kwargs: object) -> None:
            monkeypatch.setattr(bot.orchestrator, "config", repriced_config)

        monkeypatch.setattr(
            coordinator.deps.delivery_gateway.deps.response_hooks,
            "_emit_after_response",
            publish_after_delivery,
        )
    steps = answer("Done.", usage(1_000, 100))
    if usage_kind == "unknown-child":

        async def receive_child() -> None:
            receive_subagent_cost("child-run", None, unknown=True)

        steps.insert(0, Await(receive_child))
    model = ScriptedModel([steps], identity=model_identity(config.models["default"]))
    if usage_kind == "partial":
        _with_interrupted_call(model)

    install_model_providers(monkeypatch, {"default": model})
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=streaming),
    ):
        request = _plain_request(_target())
        await coordinator.generate_response(request)
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=coordinator.deps.runtime)

    # 1,000 input tokens at $5 and 100 output tokens at $30 per million, dated by when the turn was requested.
    if usage_kind in {"partial", "unknown-child"}:
        published = [
            call.kwargs["content"].get("m.new_content", call.kwargs["content"])[AI_RUN_METADATA_KEY]
            for call in bot.client.room_send.call_args_list
            if AI_RUN_METADATA_KEY in call.kwargs["content"].get("m.new_content", call.kwargs["content"])
        ]
        assert published[-1]["cost"] == {"usd": "0.008"}
        assert published[-1]["cost_unknown"] is True
    expected = {"partial": 0.0, "unpriced": 0.0, "repriced-after-delivery": 0.053}
    assert monitor._wake.is_set() is (usage_kind == "partial")
    assert monitor._spend_usd("@user:localhost") == pytest.approx(expected.get(usage_kind, 0.008))


@pytest.mark.asyncio
@pytest.mark.parametrize("used_rate_changes", [False, True], ids=["unused-rate", "used-rate"])
@pytest.mark.parametrize(
    ("scan_after_save", "streaming", "with_attempts"),
    [(False, False, True), (True, False, True), (True, True, True), (True, False, False)],
    ids=["before-save", "after-save", "after-save-streaming", "after-save-counters-only"],
)
async def test_matrix_dispatch_after_price_reload_and_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    used_rate_changes: bool,
    scan_after_save: bool,
    streaming: bool,
    with_attempts: bool,
) -> None:
    bot = _bot(tmp_path)
    coordinator = unwrap_extracted_collaborator(bot._response_runner)
    config = bot.orchestrator.config
    _budget(config, monthly_limit_usd=0.10 if scan_after_save else 0.01)
    if not used_rate_changes:
        config.models["default"].pricing = ModelPricing(input=50, output=30)
    repriced = config.model_copy(deep=True)
    repriced.models["default" if used_rate_changes else "luna"].pricing = ModelPricing(input=50, output=30)
    monitor = BudgetMonitor(
        runtime_paths=coordinator.deps.runtime_paths,
        config_provider=lambda: bot.orchestrator.config,
    )
    monkeypatch.setattr(bot.orchestrator, "_budgets", monitor)
    assert bot.client is not None
    event_ids = count()
    bot.client.room_send.side_effect = lambda **_: nio.RoomSendResponse(
        event_id=f"$response-{next(event_ids)}",
        room_id="!room:localhost",
    )
    dispatched, release = asyncio.Event(), asyncio.Event()

    async def hold_usage() -> None:
        dispatched.set()
        await release.wait()

    steps = answer("Metered.", usage(1_000, 100))
    if scan_after_save:

        async def hold_after_response(**_kwargs: object) -> None:
            await hold_usage()

        monkeypatch.setattr(
            coordinator.deps.delivery_gateway.deps.response_hooks,
            "_emit_after_response",
            hold_after_response,
        )
    else:
        steps.insert(0, Await(hold_usage))
    primary = ScriptedModel(
        [steps, answer("Primary.", usage(1, 0))],
        identity=model_identity(config.models["default"]),
    )
    fallback = ScriptedModel([answer("Fallback.", usage(1, 0))], identity=model_identity(config.models["luna"]))
    providers = {"default": pipeline_provider(primary) if with_attempts else primary, "luna": fallback}
    install_model_providers(monkeypatch, providers)
    await monitor._scan(requested=True)
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=streaming),
    ):
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(coordinator.generate_response(_plain_request(_target())))
            await asyncio.wait_for(dispatched.wait(), 8)
            monkeypatch.setattr(bot.orchestrator, "config", repriced)
            await monitor._scan(requested=True)
            assert monitor.spend_ready_for(repriced)
            assert monitor._spend_usd("@user:localhost") == pytest.approx(0.053 if scan_after_save else 0.0)
            release.set()
        immediate_spend = monitor._spend_usd("@user:localhost")
        public = [
            call.kwargs["content"].get("m.new_content", call.kwargs["content"])[AI_RUN_METADATA_KEY]
            for call in bot.client.room_send.call_args_list
            if AI_RUN_METADATA_KEY in call.kwargs["content"].get("m.new_content", call.kwargs["content"])
        ]
        assert public[-1]["cost"]["usd"] == ("0.008" if used_rate_changes else "0.053")
        next_request = _plain_request(_target(reply_to_event_id="$next"), source_event_id="$next")
        await coordinator.generate_response(next_request)
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=coordinator.deps.runtime)
    immediate_with_next = monitor._spend_usd("@user:localhost")
    await monitor._scan(requested=True)
    assert monitor._spend_usd("@user:localhost") == pytest.approx(immediate_with_next)

    assert (len(primary.requests), len(fallback.requests)) == ((2, 0) if scan_after_save else (1, 1))
    assert immediate_spend == pytest.approx(0.053)
    assert not monitor._wake.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("new_rate", [50, 1, None], ids=["increase", "decrease", "removed"])
async def test_saved_matrix_turn_replaces_its_old_rate_before_recount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    new_rate: int | None,
) -> None:
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    generation = bot.orchestrator.config
    _budget(generation, monthly_limit_usd=0.01)
    generation.models["default"].pricing = ModelPricing(input=5 if new_rate == 50 else 50, output=30)
    live = generation.model_copy(deep=True)
    live.models["default"].pricing = None if new_rate is None else ModelPricing(input=new_rate, output=30)
    monitor = BudgetMonitor(runtime_paths=runner.deps.runtime_paths, config_provider=lambda: bot.orchestrator.config)
    monkeypatch.setattr(bot.orchestrator, "_budgets", monitor)
    assert bot.client is not None
    event_ids = count()
    bot.client.room_send.side_effect = lambda **_: nio.RoomSendResponse(
        event_id=f"$response-{next(event_ids)}",
        room_id="!room:localhost",
    )

    async def reload_after_save(**_kwargs: object) -> None:
        if bot.orchestrator.config is generation:
            await monitor._scan(requested=True)
            assert monitor._spend_usd("@user:localhost") == pytest.approx(0.008 if new_rate == 50 else 0.053)
            monkeypatch.setattr(bot.orchestrator, "config", live)

    monkeypatch.setattr(runner.deps.delivery_gateway.deps.response_hooks, "_emit_after_response", reload_after_save)
    primary = ScriptedModel(
        [answer("Metered.", usage(1_000, 100)), answer("Primary.", usage(1, 0))],
        identity=model_identity(generation.models["default"]),
    )
    fallback = ScriptedModel([answer("Fallback.", usage(1, 0))], identity=model_identity(generation.models["luna"]))
    install_model_providers(monkeypatch, {"default": pipeline_provider(primary), "luna": fallback})
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        await runner.generate_response(_plain_request(_target()))
        first_spend = monitor._spend_usd("@user:localhost")
        public = [
            body[AI_RUN_METADATA_KEY]
            for call in bot.client.room_send.call_args_list
            if AI_RUN_METADATA_KEY in (body := call.kwargs["content"].get("m.new_content", call.kwargs["content"]))
        ]
        assert public[-1]["cost"]["usd"] == ("0.008" if new_rate == 50 else "0.053")
        await runner.generate_response(_plain_request(_target(reply_to_event_id="$next"), source_event_id="$next"))
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=runner.deps.runtime)
    assert (len(primary.requests), len(fallback.requests)) == ((1, 1) if new_rate == 50 else (2, 0))
    assert first_spend == pytest.approx({50: 0.053, 1: 0.004, None: 0.0}[new_rate])
    immediate = monitor._spend_usd("@user:localhost")
    await monitor._scan(requested=True)
    assert monitor._spend_usd("@user:localhost") == pytest.approx(immediate)


@pytest.mark.asyncio
@pytest.mark.parametrize("incomplete", [False, True], ids=["known-unpriced-member", "missing-priced-member-usage"])
async def test_suppressed_team_reply_settles_completed_generation_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    incomplete: bool,
) -> None:
    """Withholding delivery must not turn a completed unpriced member into unknown spend."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    config = runner.deps.runtime.config
    _budget(config, monthly_limit_usd=0.01)
    config.models["member"] = ModelConfig(
        provider="openai",
        id="member-model",
        pricing=ModelPricing(input=5, output=30) if incomplete else None,
    )
    config.agents["reviewer"] = AgentConfig(display_name="Reviewer", model="member", rooms=["!room:localhost"])
    persist_entity_accounts(config, runner.deps.runtime_paths)
    config.defaults.show_stop_button = False
    config.defaults.show_tool_calls = False
    monitor = BudgetMonitor(runtime_paths=runner.deps.runtime_paths, config_provider=lambda: config)
    monkeypatch.setattr(bot.orchestrator, "_budgets", monitor)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    primary = ScriptedModel(
        [
            calls(
                tool_call("delegate_task_to_member", "member", member_id="reviewer", task="Review"),
                metrics=usage(1000, 100),
            ),
            answer("Team result.", usage(1000, 100)),
            answer("Primary.", usage(0, 0)),
        ],
        identity=model_identity(config.models["default"]),
    )
    member_turn = (
        [
            TextDelta("Member result."),
            TurnCompleted(message=Message(role="assistant", content="Member result."), stop_reason="end"),
        ]
        if incomplete
        else answer("Member result.", usage(100, 10))
    )
    member = ScriptedModel([member_turn], identity=model_identity(config.models["member"]))
    fallback = ScriptedModel([answer("Fallback.", usage(0, 0))], identity=model_identity(config.models["luna"]))
    install_model_providers(
        monkeypatch,
        {
            name: pipeline_provider(model)
            for name, model in {"default": primary, "member": member, "luna": fallback}.items()
        },
    )
    suppressed: list[str] = []

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def suppress_team(ctx: BeforeResponseContext) -> None:
        if ctx.draft.response_kind == "team":
            suppressed.append(ctx.draft.response_text)
            ctx.draft.suppress = True

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("budget", [suppress_team])])
    await monitor._scan(requested=True)
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        await runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=["reviewer"],
            team_mode="coordinate",
        )
        assert len(member.requests) == 1
        assert len(suppressed) == 1
        assert "Team result." in suppressed[0]
        immediate_spend = monitor._spend_usd("@user:localhost")
        recount = monitor._wake.is_set()
        await runner.generate_response(_plain_request(_target(reply_to_event_id="$next"), source_event_id="$next"))
        assert (len(primary.requests), len(fallback.requests)) == ((3, 0) if incomplete else (2, 1))
        assert recount is incomplete
        assert immediate_spend == pytest.approx(0 if incomplete else 0.016)
    await monitor._scan(requested=True)
    assert monitor._spend_usd("@user:localhost") == pytest.approx(0.016)


def _budgets_with_spend(
    coordinator: ResponseRunner,
    monkeypatch: pytest.MonkeyPatch,
    spend_usd: float,
) -> BudgetMonitor:
    """Install an idle budget monitor whose latest scan of this month charged Alice ``spend_usd``."""
    config = coordinator.deps.runtime.config
    _budget(config, monthly_limit_usd=None)
    monitor = BudgetMonitor(runtime_paths=coordinator.deps.runtime_paths, config_provider=lambda: config)
    set_month_spend(monitor, {_ALICE: spend_usd})
    monkeypatch.setattr(coordinator.deps.runtime.orchestrator, "_budgets", monitor)
    return monitor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "cost", "spend_usd", "scan_requested"),
    [
        (Completed(), 0.25, 23.25, False),
        (Completed(), 0.0, 23.0, False),
        (Completed(), None, 23.0, True),
        (Cancelled("user_stop"), None, 23.0, True),
        (Failed(FailureCause.ERROR), None, 23.0, True),
        (Owed(), None, 23.0, True),
    ],
    ids=["priced", "unpriced", "incomplete", "stopped", "failed", "owed"],
)
async def test_a_finished_reply_adds_its_known_cost_or_requests_a_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: TurnEnding,
    cost: float | None,
    spend_usd: float,
    scan_requested: bool,
) -> None:
    """A stopped, failed, or owed reply reports no cost, though its run's usage is stored, so budgets recount."""
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    monitor = _budgets_with_spend(coordinator, monkeypatch, 23.0)

    await apply_post_response_effects(
        FinalDeliveryOutcome(ending=ending, response_cost_usd=cost),
        ResponseOutcome(),
        PostResponseEffectsDeps(
            logger=MagicMock(),
            notify_response_finished=coordinator.locked.response_finished_notifier(
                ("$event",),
                _ALICE,
                datetime.now(UTC),
            ),
        ),
    )

    assert monitor._spend_usd(_ALICE) == spend_usd
    assert monitor._wake.is_set() is scan_requested


def test_a_finished_approval_continuation_recounts_instead_of_adding_its_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The latest scan may already hold the usage the run stored before its pause, so the turn's cost is not added."""
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    monitor = _budgets_with_spend(coordinator, monkeypatch, 23.0)

    deps = coordinator.approvals._approval_post_response_deps(approval_continuation(requester_id=_ALICE), [])
    assert deps.notify_response_finished is not None
    deps.notify_response_finished(4.0, True)

    assert monitor._spend_usd(_ALICE) == 23.0
    assert monitor._wake.is_set()


def test_budgets_hear_of_a_finished_reply_when_automations_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    monitor = _budgets_with_spend(coordinator, monkeypatch, 23.0)
    automations = MagicMock()
    automations.response_finished.side_effect = RuntimeError("automation store unavailable")
    monkeypatch.setattr(coordinator.deps.runtime.orchestrator, "_automations", automations)

    with pytest.raises(RuntimeError, match="automation store unavailable"):
        coordinator.locked.response_finished_notifier(("$event",), _ALICE, datetime.now(UTC))(0.5, True)

    assert monitor._spend_usd(_ALICE) == 23.5


def _spent(runtime_paths: RuntimePaths, spend_usd: float) -> BudgetMonitor:
    """Return a monitor reporting ``spend_usd`` for the delegating owner this month."""
    return budget_monitor_with_spend(runtime_paths, {"@alice:example.org": spend_usd})


def _delegation_config() -> Config:
    config = _make_config(
        {
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
            "child": AgentConfig(display_name="Child"),
        },
    )
    _budget(config, monthly_limit_usd=10)
    return config


def _owner() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="leader",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="parent-session",
    )


@pytest.mark.parametrize(("spend", "expected"), [(12.0, "luna"), (3.0, "default")])
def test_delegated_child_model_follows_the_owners_budget(tmp_path: Path, spend: float, expected: str) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    child = prepare_child_turn(
        "leader",
        "child",
        "Do the work",
        owner=_owner(),
        config=_delegation_config(),
        runtime_paths=runtime_paths,
        depth=0,
        budget_monitor=_spent(runtime_paths, spend),
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )

    assert child.model_name == expected


def test_delegated_follow_up_returns_to_the_requested_model_under_budget(tmp_path: Path) -> None:
    """A subagent first run on the fallback uses its requested model again once spend is under the cap."""
    config = _delegation_config()
    runtime_paths = _runtime_paths(tmp_path)
    first = prepare_child_turn(
        "leader",
        "child",
        "Do the work",
        owner=_owner(),
        config=config,
        runtime_paths=runtime_paths,
        depth=0,
        budget_monitor=_spent(runtime_paths, 12.0),
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )

    follow_up = prepare_child_turn(
        "leader",
        "child",
        "Continue",
        owner=_owner(),
        config=config,
        runtime_paths=runtime_paths,
        depth=0,
        budget_monitor=_spent(runtime_paths, 3.0),
        previous=first,
        model=None,
        agent_mode="standard",
        persona=None,
    )

    assert (first.model_name, first.requested_model_name) == ("luna", "default")
    assert (follow_up.model_name, follow_up.requested_model_name) == ("default", "default")


@pytest.mark.asyncio
async def test_delegated_follow_up_keeps_a_model_switched_to_during_the_run(tmp_path: Path) -> None:
    """A model the child switched to mid-run is what its follow-ups ask for, with or without budgets."""
    config = _delegation_config()
    config.models["alternate"] = ModelConfig(provider="openai", id="gpt-6-astra")
    runtime_paths = _runtime_paths(tmp_path)
    child = prepare_child_turn(
        "leader",
        "child",
        "Do the work",
        owner=_owner(),
        config=config,
        runtime_paths=runtime_paths,
        depth=0,
        budget_monitor=_spent(runtime_paths, 0.0),
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )

    await note_child_run_id(child, "after-switch", runtime_paths, model_name="alternate")
    follow_up = prepare_child_turn(
        "leader",
        "child",
        "Continue",
        owner=_owner(),
        config=config,
        runtime_paths=runtime_paths,
        depth=0,
        budget_monitor=_spent(runtime_paths, 0.0),
        previous=child,
        model=None,
        agent_mode="standard",
        persona=None,
    )

    assert (follow_up.model_name, follow_up.requested_model_name) == ("alternate", "alternate")


@pytest.mark.asyncio
async def test_direct_delegation_reads_the_orchestrators_budget_monitor(tmp_path: Path) -> None:
    config = _delegation_config()
    runtime_paths = _runtime_paths(tmp_path)
    tools = DelegateTools(
        "leader",
        runtime_paths,
        config,
        agent_workspace_root_path(runtime_paths.storage_root, "leader"),
        execution_identity=_owner(),
        delegation_executor=default_delegation_executor(),
    )
    context = replace(
        _delegate_runtime_context(config, runtime_paths, execution_identity=_owner()),
        orchestrator=MagicMock(budgets=_spent(runtime_paths, 12.0)),
    )

    with (
        tool_runtime_context(context),
        patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            return_value=TurnResult("Child completed."),
        ) as response,
    ):
        await tools.run_subagent(agent_name="child", task="Do the work")

    assert response.await_args.args[0].active_model_name == "luna"


def _openai_config() -> Config:
    config = Config(
        agents={
            "general": AgentConfig(display_name="GeneralAgent", rooms=[]),
            "code": AgentConfig(display_name="CodeAgent", model="local", rooms=[]),
        },
        teams={
            "super_team": TeamConfig(
                display_name="Super Team",
                role="Team",
                agents=["general", "code"],
                model="default",
            ),
        },
        models={
            "default": ModelConfig(provider="ollama", id="test-model", pricing=ModelPricing(input=5, output=30)),
            "local": ModelConfig(provider="ollama", id="local-model"),
            "luna": ModelConfig(provider="ollama", id="cheap-model", pricing=ModelPricing(input=0.2, output=1.25)),
        },
        router=RouterConfig(model="default"),
        budgets=BudgetsConfig(fallback_model="luna", monthly_limit_usd=0),
    )
    for entity in (config.agents["general"], config.agents["code"], config.teams["super_team"]):
        entity.access = ResponderAccessConfig(users=["@alice:localhost"])
    return config


@contextmanager
def _openai_client(tmp_path: Path, config: Config, *, authenticated: bool) -> Iterator[TestClient]:
    process_env = (
        {
            "OPENAI_COMPAT_API_KEYS": "alice-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps({"alice-key": "@alice:localhost"}),
        }
        if authenticated
        else {"OPENAI_COMPAT_ALLOW_UNAUTHENTICATED": "true"}
    )
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env=process_env,
    )
    persist_entity_accounts(config, runtime_paths)
    app = openai_compat_app(runtime_paths)
    publish_api_config(app, config)
    with TestClient(app, base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize(("authenticated", "expected"), [(True, "luna"), (False, "default")])
def test_openai_compat_agent_completion_budgets_mapped_requesters(
    tmp_path: Path,
    authenticated: bool,
    expected: str,
) -> None:
    with (
        _openai_client(tmp_path, _openai_config(), authenticated=authenticated) as client,
        patch(
            "mindroom.api.openai_compat.ai_response",
            new_callable=completed_ai_response_mock,
            return_value="Hi",
        ) as response,
    ):
        reply = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"} if authenticated else {},
            json={"model": "general", "messages": [{"role": "user", "content": "Hello"}]},
        )

    assert reply.status_code == 200
    assert response.await_args.args[0].active_model_name == expected


def _memberless_team(leader: ScriptedModel | None = None) -> BuiltTeam:
    """Return what ``_build_detached_team`` builds for a team whose leader answers on its own: no members materialized."""
    model = leader or ScriptedModel([answer("Team answer")])
    return built_team(team_spec("super-team", "Super Team", model, "You lead the team.", ()))


def _prepared_team_turn() -> tuple[PreparedExecutionContext, dict[str, Any]]:
    """Return a prepared team turn of one prompt, with no history to replay."""
    prepared = PreparedExecutionContext(
        turn=TurnMessages(prompt=Message(role="user", content="Build it"), context=()),
        unseen_event_ids=[],
        prepared_history=PreparedHistoryState(native_history=None),
        runtime_model_name="luna",
    )
    return prepared, {}


@pytest.mark.parametrize("stream", [False, True])
def test_openai_compat_team_completion_budgets_priced_models(tmp_path: Path, stream: bool) -> None:
    with (
        _openai_client(tmp_path, _openai_config(), authenticated=True) as client,
        patch("mindroom.teams.envelope._build_detached_team", return_value=_memberless_team()) as build,
        patch(
            "mindroom.teams.envelope._prepare_materialized_team_execution",
            new=AsyncMock(return_value=_prepared_team_turn()),
        ) as prepare,
    ):
        reply = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "team/super_team", "messages": [{"role": "user", "content": "Build it"}], "stream": stream},
        )

    assert reply.status_code == 200
    expected = TeamTurnModelSelection(team_model_name="luna", member_model_names={"general": "luna", "code": "local"})
    assert build.call_args.kwargs["models"] == expected
    assert prepare.await_args.kwargs["runtime_model"].model_name == "luna"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("model", "cost"),
    [("general", 0.000325), ("general", None), ("general", 0.0), ("team/super_team", 0.000325)],
    ids=["agent", "partial-agent", "unpriced-agent", "team"],
)
def test_openai_compat_completion_adds_its_cost_for_its_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    cost: float | None,
    stream: bool,
) -> None:
    config = _openai_config()
    model_name = "luna"
    if cost == 0.0:
        model_name = "local"
        config.agents["general"].model = model_name
    live = config

    async def publish_before_usage() -> None:
        nonlocal live
        if model.startswith("team/"):
            live = config.model_copy(deep=True)
            live.models["luna"].pricing = ModelPricing(input=2, output=12.5)

    provider = ScriptedModel(
        [[Await(publish_before_usage), *answer("Hi", usage(1_000, 100))]],
        identity=model_identity(config.models[model_name]),
    )
    if cost is None:
        _with_interrupted_call(provider)
    install_model_providers(monkeypatch, {model_name: provider})
    monitor = BudgetMonitor(runtime_paths=_runtime_paths(tmp_path), config_provider=lambda: live)
    set_month_spend(monitor, {})
    with (
        _openai_client(tmp_path, config, authenticated=True) as client,
        patch.object(monitor, "response_finished", wraps=monitor.response_finished) as response_finished,
        patch("mindroom.ai.build_memory_prompt_parts", new=AsyncMock(return_value=MemoryPromptParts())),
        patch("mindroom.teams.envelope._build_detached_team", return_value=_memberless_team(provider)),
        patch(
            "mindroom.teams.envelope._prepare_materialized_team_execution",
            new=AsyncMock(return_value=_prepared_team_turn()),
        ),
    ):
        bind_test_embedded_runtime(client.app, budget_monitor=monitor)
        reply = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": model, "messages": [{"role": "user", "content": "Hello"}], "stream": stream},
        )

    assert reply.status_code == 200
    # Alice is over her zero cap, so the reply runs on luna: 1,000 input tokens at $0.20 and 100 at $1.25 per million.
    response_finished.assert_called_once()
    requester, _, started_at = response_finished.call_args.args
    assert requester == "@alice:localhost"
    expected = 0.00325 if model.startswith("team/") else cost
    assert monitor._spend_usd(requester) == pytest.approx(expected or 0.0)
    assert monitor._wake.is_set() is (expected is None)
    assert started_at <= datetime.now(UTC)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_usage", [False, True], ids=["known-unpriced-fallback", "missing-priced-usage"])
async def test_disconnected_agent_stream_settles_completed_generation_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_usage: bool,
) -> None:
    """An ASGI failure sending [DONE] must not discard known spend from the completed turn."""
    config = _openai_config()
    config.agents["general"].tools = [PROBE_TOOL]
    config.memory.backend = "none"
    config.budgets = BudgetsConfig(fallback_model="luna", monthly_limit_usd=0.005)
    config.models["default"].fallbacks = ["local"]
    if missing_usage:
        config.models["local"].pricing = ModelPricing(input=5, output=30)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "alice-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps({"alice-key": _ALICE}),
        },
    )
    persist_entity_accounts(config, paths)
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    publish_api_config(app, config)
    primary = model_identity(config.models["default"])
    quota_error = ProviderError("quota", provider=primary.provider, status_code=429, code=QUOTA_EXHAUSTED)
    quota_fallback_turn = (
        [
            TextDelta("Quota fallback."),
            TurnCompleted(message=Message(role="assistant", content="Quota fallback."), stop_reason="end"),
        ]
        if missing_usage
        else answer("Quota fallback.", usage(1_000, 100))
    )
    models = {
        "default": ScriptedModel(
            [
                calls(tool_call("read_file", "read", path="note"), metrics=usage(1_000, 100)),
                [raising(quota_error)],
                answer("Primary.", usage(0, 0)),
            ],
            identity=primary,
        ),
        "local": ScriptedModel(
            [quota_fallback_turn, answer("Quota fallback again.", usage(0, 0))],
            identity=model_identity(config.models["local"]),
        ),
        "luna": ScriptedModel(
            [answer("Budget fallback.", usage(0, 0))],
            identity=model_identity(config.models["luna"]),
        ),
    }
    monkeypatch.setattr(
        provider_registry,
        "_build_single_provider",
        lambda _config, _paths, model, **_kwargs: pipeline_provider(models[model]),
    )
    sent: list[bytes] = []

    async def disconnect_at_done(scope: Scope, receive: Receive, send: Send) -> None:
        async def send_until_done(message: ASGIMessage) -> None:
            body = message.get("body", b"")
            if body == b"data: [DONE]\n\n":
                msg = "client left at [DONE]"
                raise OSError(msg)
            sent.append(body)
            await send(message)

        await app({**scope, "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, send_until_done)

    await monitor._scan(requested=True)
    request = {"model": "general", "messages": [{"role": "user", "content": "Read the note"}]}
    with registered_probe_tools():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=disconnect_at_done),
            base_url="http://localhost",
            headers={"Authorization": "Bearer alice-key"},
        ) as client:
            with pytest.raises(ClientDisconnect):
                await client.post("/v1/chat/completions", json={**request, "stream": True})
            assert any(b'"finish_reason":"stop"' in chunk for chunk in sent)
            assert (len(models["default"].requests), len(models["local"].requests)) == (2, 1)
            immediate = monitor._spend_usd(_ALICE)
            recount = monitor._wake.is_set()
            next_reply = await client.post("/v1/chat/completions", json=request)
            assert next_reply.status_code == 200
            assert len(models["luna"].requests) == (0 if missing_usage else 1)
            assert immediate == pytest.approx(0.0 if missing_usage else 0.008)
            assert recount is missing_usage
    await monitor._scan(requested=True)
    assert monitor._spend_usd(_ALICE) == pytest.approx(0.008)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guarded", "fallback_priced"),
    [(False, True), (True, True), (True, False)],
    ids=["provider-quota", "guard-verified-exhaustion", "unpriced-guard-fallback"],
)
async def test_capped_user_only_skips_fallbacks_that_would_add_tracked_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    guarded: bool,
    fallback_priced: bool,
) -> None:
    """A cached voice model still checks monthly spend and uses the standard policy for guarded failures."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mindroom.matrix_rtc.call_tools import _CallAgentCache  # noqa: PLC0415

    config = _make_config({"leader": AgentConfig(display_name="Leader", model="opus")})
    config.models["opus"] = (
        ModelConfig(
            provider="codex",
            id=f"budget-{tmp_path.name}",
            fallbacks=["bedrock-opus"],
            extra_kwargs={"auth_scope": "user", "connection": "work", "require_included_usage": True},
        )
        if guarded
        else ModelConfig(provider="synthetic", id="opus-sub", fallbacks=["bedrock-opus"])
    )
    config.models["bedrock-opus"] = ModelConfig(
        provider="synthetic",
        id="bedrock-paid",
        pricing=ModelPricing(input=5, output=25) if fallback_priced else None,
    )
    config.models["local"] = ModelConfig(provider="synthetic", id="local-free")
    config.budgets = BudgetsConfig(fallback_model="local", monthly_limit_usd=10.0)
    paths = _runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)

    opus_identity = model_identity(config.models["opus"])
    quota_error = (
        CodexIncludedUsageExhausted("included usage exhausted", provider=opus_identity.provider)
        if guarded
        else ProviderError("quota", provider=opus_identity.provider, status_code=429, code=QUOTA_EXHAUSTED)
    )
    models_by_ref = {
        "opus": ScriptedModel([[raising(quota_error)]], identity=opus_identity),
        "bedrock-opus": ScriptedModel([answer("paid")], identity=model_identity(config.models["bedrock-opus"])),
    }
    monkeypatch.setattr(
        provider_registry,
        "_build_single_provider",
        lambda _cfg, _paths, name, **_kw: models_by_ref[name],
    )

    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    base_ctx = _delegate_runtime_context(config, paths, execution_identity=replace(_owner(), requester_id=_ALICE))
    context = replace(
        base_ctx,
        requester_id=_ALICE,
        orchestrator=SimpleNamespace(budgets=monitor, config=config),
        active_model_name="opus",
    )
    # Build the reusable voice agent while Alice is still under budget (spend = 0 < 10).
    cache = _CallAgentCache(
        agent_name="leader",
        config=config,
        runtime_paths=paths,
        context=context,
        active_model_name="opus",
    )
    reusable_build, _ = cache._build(knowledge=None, refresh_scheduler=None)

    # Alice crosses her cap before the next call turn reuses the cached build.
    set_month_spend(monitor, {_ALICE: 12.0})
    request = ModelRequest(messages=(Message(role="user", content="hello"),))
    with tool_runtime_context(context):
        if fallback_priced:
            with pytest.raises(ProviderError) as error:
                await complete(reusable_build.spec.model, request)
            assert error.value is quota_error
        else:
            assert (await complete(reusable_build.spec.model, request)).message.meta.fallback_model == "bedrock-opus"

    assert len(models_by_ref["opus"].requests) == 1
    assert len(models_by_ref["bedrock-opus"].requests) == (0 if fallback_priced else 1)


def test_retargeted_fallback_checks_live_prices_for_its_retained_identity(tmp_path: Path) -> None:
    config = _make_config({"leader": AgentConfig(display_name="Leader")})
    _budget(config)
    paths = _runtime_paths(tmp_path)
    pinned = config.models["backup"] = ModelConfig(provider="openai", id="retained-model")
    live = config.model_copy(deep=True)
    live.models["backup"] = ModelConfig(provider="ollama", id="local-free")
    live.budgets = BudgetsConfig(fallback_model="backup", monthly_limit_usd=0)
    live.models["priced-retained"] = pinned.model_copy(update={"pricing": ModelPricing(input=5, output=25)})

    assert budget_allows_model_fallback(config, config, paths, None, _ALICE, "backup")
    assert budget_allows_model_fallback(live, live, paths, None, _ALICE, "backup")
    assert not budget_allows_model_fallback(config, live, paths, None, _ALICE, "backup")


def test_context_scope_precedence_and_restoration(tmp_path: Path) -> None:
    """Nested conversation/detached scopes preserve precedence, never borrow detached monitors, and restore cleanly."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex  # noqa: PLC0415
    from mindroom.tool_system.context_scope import (  # noqa: PLC0415
        current_budget_monitor,
        current_requester_id,
        detached_requester_context,
        get_detached_requester_context,
        get_tool_runtime_context,
        tool_runtime_context,
    )
    from mindroom.tool_system.runtime_context import DetachedRequesterContext  # noqa: PLC0415

    bob = "@bob:localhost"
    config = _make_config({"leader": AgentConfig(display_name="Leader")})
    paths = _runtime_paths(tmp_path)
    detached_monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    conv_monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    detached = DetachedRequesterContext(
        requester_id=_ALICE,
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=detached_monitor,
    )
    base_ctx = _delegate_runtime_context(config, paths, execution_identity=replace(_owner(), requester_id=bob))
    conv_with_monitor = replace(base_ctx, requester_id=bob, orchestrator=SimpleNamespace(budgets=conv_monitor))
    conv_without_monitor = replace(base_ctx, requester_id=bob, orchestrator=SimpleNamespace(budgets=None))

    assert (current_budget_monitor(), current_requester_id()) == (None, None)
    with detached_requester_context(detached):
        assert get_detached_requester_context() is detached
        assert (current_budget_monitor(), current_requester_id()) == (detached_monitor, _ALICE)

        with tool_runtime_context(conv_with_monitor):
            assert get_tool_runtime_context() is conv_with_monitor
            assert (current_budget_monitor(), current_requester_id()) == (conv_monitor, bob)

            # Clearing conversation exposes enclosing detached authority.
            with tool_runtime_context(None):
                assert get_tool_runtime_context() is None
                assert (current_budget_monitor(), current_requester_id()) == (detached_monitor, _ALICE)

            assert (current_budget_monitor(), current_requester_id()) == (conv_monitor, bob)

        # A conversation context with budget_monitor=None must NOT borrow detached's monitor.
        with tool_runtime_context(conv_without_monitor):
            assert current_requester_id() == bob
            assert current_budget_monitor() is None

        assert (current_budget_monitor(), current_requester_id()) == (detached_monitor, _ALICE)

    assert (get_tool_runtime_context(), get_detached_requester_context()) == (None, None)
    assert (current_budget_monitor(), current_requester_id()) == (None, None)
