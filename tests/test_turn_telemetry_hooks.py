"""Terminal reply hooks share one typed summary of the run that settled the turn."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_TURN_ENDED,
    EVENT_TURN_PAUSED,
    EVENT_TURN_RESOLVE_PLAN,
    EVENT_TURN_RESUMED,
    EVENT_TURN_STARTED,
    TurnPlan,
)
from mindroom.llm.errors import AuthenticationFailed, ProviderUnavailable
from mindroom.llm.provider import ModelIdentity, StreamProgress, UsageReported
from mindroom.providers.identity import model_identity
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.session_storage.agent_storage import create_session_storage
from tests.fakes.scripted_model import answer, calls, tool_call, usage
from tests.providers.gemini_ollama_support import gemini_without_final_usage, priced_gemini_model
from tests.providers.golden_support import pipeline_provider
from tests.response_runner_helpers import _plain_request, _target
from tests.scripted_agent_helpers import raising
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_mocks import install_model_providers
from tests.test_reply_endings_characterization import (  # noqa: F401 - echo_tool is a pytest fixture
    _ECHO_TOOL,
    _require_echo_approval,
    _stop,
    _streams_then_blocks,
    _team_reply,
    _team_scripts,
    _turn,
    _wait_shown,
    echo_tool,
)
from tests.test_turn_lifecycle_events import _publish_hooks
from tests.usage_helpers import usage_rows

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.hooks.context import (
        AfterResponseContext,
        CancelledResponseContext,
        TurnLifecycleContext,
        TurnPlanContext,
    )
    from mindroom.run_telemetry import RunTelemetry
    from tests.test_reply_endings_characterization import _Turn

pytestmark = pytest.mark.asyncio


def _observe(bot: AgentBot, extra_hooks: tuple[object, ...] = ()) -> list[tuple[str, RunTelemetry | None]]:
    """Record lifecycle and delivery notifications with the run each can see."""
    seen: list[tuple[str, RunTelemetry | None]] = []

    def record(event: str) -> object:
        @hook(event, name=event.replace(":", "_"))
        async def observe(ctx: AfterResponseContext | CancelledResponseContext | TurnLifecycleContext) -> None:
            seen.append((ctx.event_name, ctx.run))

        return observe

    _publish_hooks(
        bot,
        [
            *(
                record(event)
                for event in (
                    EVENT_TURN_STARTED,
                    EVENT_TURN_PAUSED,
                    EVENT_TURN_RESUMED,
                    EVENT_TURN_ENDED,
                    EVENT_MESSAGE_AFTER_RESPONSE,
                    EVENT_MESSAGE_CANCELLED,
                )
            ),
            *extra_hooks,
        ],
    )
    return seen


def _ended_run(seen: list[tuple[str, RunTelemetry | None]]) -> RunTelemetry:
    event, run = seen[-1]
    assert event == EVENT_TURN_ENDED
    assert run is not None
    return run


def _install_priced_default(turn: _Turn, monkeypatch: pytest.MonkeyPatch) -> None:
    model = turn.bot.config.models["default"]
    model.pricing = ModelPricing(input=1, output=2)
    turn.models["default"].identity = model_identity(model)
    install_model_providers(monkeypatch, {"default": pipeline_provider(turn.models["default"])})


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_terminal_hooks_share_usage_and_recorded_tool_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """Usage and tool failures do not depend on visible tool trace or response transport."""
    first, second = usage(10, 2), usage(14, 3)
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "bad-arguments"), metrics=first), answer("Done.", second)]},
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(turn.models["default"])})
    seen = _observe(turn.bot)
    await turn.runner.generate_response(_plain_request(_target()))

    [(started, no_run), (after, run), (ended, terminal)] = seen
    assert (started, after, ended) == (EVENT_TURN_STARTED, EVENT_MESSAGE_AFTER_RESPONSE, EVENT_TURN_ENDED)
    assert no_run is None
    assert run is not None
    assert run is terminal
    assert run.tokens == first.tokens + second.tokens
    assert run.cost_usd is None
    assert run.cost_unknown
    assert run.subagents_cost_usd is None
    assert (run.tool_count, run.tool_error_count) == (1, 1)
    attempt_ids = {call.provider_attempt_id for call in run.provider_calls}
    assert len(run.provider_calls) == len(attempt_ids) == 2
    assert {call.run_id for call in run.provider_calls} == {run.run_id}


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("with_tool", [False, True], ids=["one-request", "two-requests"])
async def test_terminal_hook_keeps_gemini_provisional_usage_without_final_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_tool: bool,
) -> None:
    """A missing final usage report does not erase a priced subtotal, even after a fully priced request."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, tools=[_ECHO_TOOL], scripts={"default": []})
    model = priced_gemini_model()
    turn.bot.config.models["default"] = model
    provider = gemini_without_final_usage(model, tmp_path / "gemini", with_tool=with_tool)
    install_model_providers(monkeypatch, {"default": provider})
    seen = _observe(turn.bot)
    await turn.runner.generate_response(_plain_request(_target()))

    run = _ended_run(seen)
    assert run.tool_count == int(with_tool)
    assert run.tool_error_count == 0
    assert [call.cost_usd for call in run.provider_calls] == ([0.10, 0.02] if with_tool else [0.02])
    assert [call.cost_unknown for call in run.provider_calls] == ([False, True] if with_tool else [True])
    assert run.cost_usd == pytest.approx(Decimal("0.12" if with_tool else "0.02"))
    assert run.cost_unknown


async def test_budget_selection_and_provider_failover_have_distinct_predecessors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The budget selects a configured alias before that provider chain runs."""
    unavailable = raising(AuthenticationFailed("route unavailable", provider="Synthetic"))

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"budget": [[unavailable]], "backup": [answer("Backup.", usage(3, 1))]},
    )
    config = turn.bot.config
    config.models["default"].pricing = ModelPricing(input=1, output=1)
    config.models["budget"] = ModelConfig(provider="openai", id="budget-route")
    config.models["backup"] = ModelConfig(
        provider="openai",
        id="backup-route",
        pricing=ModelPricing(input=1, output=2),
    )
    config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="budget")
    turn.models["budget"].identity = ModelIdentity(id="budget-route", provider="Synthetic")
    turn.models["backup"].identity = ModelIdentity(id="backup-route", provider="OpenAI")
    backup = pipeline_provider(turn.models["backup"])
    budget = WrappedProvider(
        pipeline_provider(turn.models["budget"]),
        partial(
            fallback_stream,
            primary=ChainModel("budget", None, lambda: turn.models["budget"], "turn-telemetry-budget"),
            chain=[ChainModel("backup", None, lambda: backup, "turn-telemetry-backup")],
        ),
    )
    install_model_providers(monkeypatch, {"budget": budget})
    seen = _observe(turn.bot)
    await turn.runner.generate_response(_plain_request(_target()))

    run = _ended_run(seen)
    assert (run.model_name, run.fallback_from, run.budget_fallback_from) == ("backup", "budget", "default")
    assert run.cost_usd == Decimal("0.000005")
    assert not run.cost_unknown
    assert [(call.model_id, call.outcome, call.cost_usd) for call in run.provider_calls] == [
        ("budget-route", "failed", None),
        ("backup-route", "completed", 0.000005),
    ]


async def test_team_terminal_run_includes_its_members_provider_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team reports its own and each member's attempts exactly once under the same root run."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts=_team_scripts(consensus=answer("Consensus.")))
    install_model_providers(monkeypatch, {name: pipeline_provider(model) for name, model in turn.models.items()})
    seen = _observe(turn.bot)
    await _team_reply(turn)

    run = _ended_run(seen)
    assert len({call.provider_attempt_id for call in run.provider_calls}) == 4
    assert sum(call.run_id == run.run_id for call in run.provider_calls) == 2
    assert sum(call.parent_run_id == run.run_id for call in run.provider_calls) == 2


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("provisional", [False, True], ids=["no-report", "provisional-report"])
async def test_cancelled_hook_observes_the_interrupted_provider_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provisional: bool,
) -> None:
    """Cancellation publishes the interrupted run even without terminal Matrix run metadata."""
    running = asyncio.Event()
    interrupted_steps = _streams_then_blocks("Partial.", running)
    provisional_usage = usage(8, 0)
    if provisional:
        interrupted_steps.insert(0, UsageReported(provisional_usage, final=False))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", "first", text="Hi"), metrics=usage(10, 2)),
                interrupted_steps,
            ],
        },
    )
    _install_priced_default(turn, monkeypatch)
    seen = _observe(turn.bot)
    pending = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(running.wait(), timeout=10)
    await _wait_shown(turn, "Partial.")
    assert await _stop(turn)
    await asyncio.wait_for(pending, timeout=10)

    [(started, no_run), (cancelled, run), (ended, terminal)] = seen
    assert (started, cancelled, ended) == (EVENT_TURN_STARTED, EVENT_MESSAGE_CANCELLED, EVENT_TURN_ENDED)
    assert no_run is None
    assert run is not None
    assert run is terminal
    first, interrupted = run.provider_calls
    assert first.cost_usd == 0.000014
    assert interrupted.outcome == "interrupted"
    assert interrupted.tokens == (provisional_usage.tokens if provisional else None)
    assert interrupted.cost_usd == (0.000008 if provisional else None)
    assert interrupted.time_to_first_token_ms is not None
    assert run.cost_usd == Decimal("0.000022" if provisional else "0.000014")
    assert run.cost_unknown


@pytest.mark.parametrize("provisional", [False, True], ids=["buffered-arguments", "provisional-usage"])
async def test_transport_failure_after_provider_progress_keeps_incomplete_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provisional: bool,
) -> None:
    """A retry after a transport failure reports the first dispatch, even with no visible output or final usage."""
    disconnect = raising(ProviderUnavailable("Connection dropped", provider="OpenAI"))

    partial = usage(8, 0)
    progress = UsageReported(partial, final=False) if provisional else StreamProgress()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [[progress, disconnect], answer("Recovered.", usage(3, 1))]},
    )
    _install_priced_default(turn, monkeypatch)
    seen = _observe(turn.bot)
    await turn.runner.generate_response(_plain_request(_target()))

    run = _ended_run(seen)
    interrupted, completed = run.provider_calls
    assert (interrupted.outcome, interrupted.time_to_first_token_ms) == ("interrupted", None)
    assert interrupted.tokens == (partial.tokens if provisional else None)
    assert interrupted.cost_usd == (0.000008 if provisional else None)
    assert completed.cost_usd == 0.000005
    assert run.cost_usd == Decimal("0.000013" if provisional else "0.000005")
    assert run.cost_unknown


async def test_failed_provider_attempt_survives_replay_rewrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A post-dispatch provider error leaves the same attempt in replay history and the usage ledger."""
    unavailable = raising(AuthenticationFailed("The provider refused this request", provider="Synthetic"))

    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [[unavailable]]})
    install_model_providers(monkeypatch, {"default": pipeline_provider(turn.models["default"])})
    await turn.runner.generate_response(_plain_request(_target()))

    [replay] = turn.agent_runs()
    assert is_interrupted_replay_run(replay)
    store = create_session_storage("general", turn.bot.config, turn.bot.runtime_paths, execution_identity=None)
    record = store.get_run(replay.run_id)
    assert record is not None
    [attempt] = record.provider_calls
    assert (attempt.run_id, attempt.outcome) == (record.run_id, "failed")
    [usage_snapshot] = usage_rows(store, record.run_id)
    assert usage_snapshot["provider_calls"] == [attempt.to_dict()]


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("team", [False, True], ids=["agent", "team"])
async def test_pause_and_resume_do_not_expose_telemetry_until_the_original_turn_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    team: bool,
) -> None:
    """The approval settles the original turn with provider calls from both legs."""
    first, second = usage(10, 2), usage(13, 4)
    approved = [calls(tool_call("echo", "call", text="hi"), metrics=first), answer("Approved.", second)]
    scripts = _team_scripts(consensus=answer("Consensus.")) if team else {"default": approved}
    if team:
        scripts["writer-model"] = approved
    turn = await _turn(tmp_path, monkeypatch, streaming=False, tools=[] if team else [_ECHO_TOOL], scripts=scripts)
    if team:
        turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    install_model_providers(monkeypatch, {name: pipeline_provider(model) for name, model in turn.models.items()})
    metadata: list[dict[str, object] | None] = []

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def propose(_ctx: TurnPlanContext) -> TurnPlan:
        return TurnPlan(routing_metadata={"chosen_by": "test"})

    @hook(EVENT_TURN_ENDED)
    async def ended_plan(ctx: TurnLifecycleContext) -> None:
        metadata.append(ctx.routing_metadata)

    seen = _observe(turn.bot, (propose, ended_plan))
    stop = turn.bot._journal_store.approval_signals.follow_ended_approvals(turn.bot.end_paused_turn)
    _require_echo_approval(turn)
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            await (_team_reply(turn) if team else turn.runner.generate_response(_plain_request(_target())))
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        stop()
        await shutdown_approval_runtime()

    assert metadata == [None if team else {"turn-events": {"chosen_by": "test"}}]
    assert seen[:3] == [(EVENT_TURN_STARTED, None), (EVENT_TURN_PAUSED, None), (EVENT_TURN_RESUMED, None)]
    [(after, run), (ended, terminal)] = seen[3:]
    assert (after, ended) == (EVENT_MESSAGE_AFTER_RESPONSE, EVENT_TURN_ENDED)
    assert run is not None
    assert run is terminal
    assert run.tokens == first.tokens + second.tokens
    assert (run.tool_count, run.tool_error_count) == (2 if team else 1, 0)
    attempt_ids = {call.provider_attempt_id for call in run.provider_calls}
    assert len(run.provider_calls) == len(attempt_ids) == (5 if team else 2)
    assert all(run.run_id in {call.run_id, call.parent_run_id} for call in run.provider_calls)
    stored = turn.team_runs() if team else turn.agent_runs()
    expected = {
        replace(call, cost_unknown=call.tokens in (first.tokens, second.tokens))
        for record in stored
        for call in record.provider_calls
    }
    assert set(run.provider_calls) == expected
