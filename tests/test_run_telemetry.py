"""Cost completeness in terminal run projections."""

from dataclasses import replace
from decimal import Decimal
from unittest.mock import Mock

import pytest

from mindroom.agent_loop.run import resumed_record
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost, receiving_subagent_cost
from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import Decoded, MessageMetrics, ProviderCall, ProviderCallOutcome, RunMetrics, TokenCounts
from mindroom.run_metadata_keys import PRIOR_USAGE_BY_RUN_METADATA_KEY, RECEIVED_DELEGATIONS_KEY
from mindroom.run_telemetry import TurnTelemetry, project_run_telemetry
from mindroom.usage import turn_storage
from mindroom.usage.turn import carry_provider_calls, carry_usage, project_turn_usage, with_prior_usage
from mindroom.usage.turn_storage import prior_provider_calls


@pytest.mark.parametrize("detailed", [False, True], ids=["root-only", "detailed"])
def test_a_run_with_partly_priced_metrics_keeps_its_known_cost(detailed: bool) -> None:
    """The aggregate is a lower bound even when the unpriced attempt is absent from the trace."""
    config = Config(models={"m": ModelConfig(provider="openai", id="priced", pricing=ModelPricing(input=1, output=2))})
    metrics = RunMetrics(tokens=TokenCounts(input_tokens=0 if detailed else 5))
    metrics.add(MessageMetrics(tokens=TokenCounts(input_tokens=10)), model_id="priced", provider="OpenAI Chat")
    if detailed:
        metrics.add(MessageMetrics(tokens=TokenCounts(input_tokens=5)), model_id="unknown", provider="OpenAI")
    run = project_run_telemetry(
        RunRecord(run_id="run", metrics=metrics),
        config,
        model_name="m",
        budget_fallback_from=None,
    )

    assert run.cost_usd == Decimal("0.00001")
    assert run.cost_unknown


@pytest.mark.parametrize(
    ("outcome", "first_token_ms", "tokens", "unknown"),
    [
        ("failed", None, TokenCounts(cache_write_tokens=3), True),
        ("completed", None, TokenCounts(reasoning_tokens=3), False),
        ("completed", 0.0, TokenCounts(), False),
        ("failed", None, None, False),
        ("interrupted", None, None, True),
        ("interrupted", 0.0, None, True),
        ("completed", None, None, True),
    ],
)
def test_attempts_with_billable_usage_or_a_missing_report_mark_cost_unknown(
    outcome: ProviderCallOutcome,
    first_token_ms: float | None,
    tokens: TokenCounts | None,
    unknown: bool,
) -> None:
    """A report of zero differs from losing usage on a potentially billed dispatch."""
    call = ProviderCall(
        provider_attempt_id="earlier",
        provider="OpenAI",
        model_id="unknown",
        started_at=0,
        duration_ms=1,
        outcome=outcome,
        time_to_first_token_ms=first_token_ms,
        tokens=tokens,
    )
    run = project_run_telemetry(
        RunRecord(run_id="run", prior_provider_calls=Decoded((call,))),
        Config(),
        model_name=None,
        budget_fallback_from=None,
    )

    assert run.provider_calls == (replace(call, cost_unknown=unknown),)
    assert run.cost_usd is None
    assert run.cost_unknown is unknown


@pytest.mark.parametrize(
    "record",
    [
        RunRecord(run_id="paused", status=RunStatus.paused),
        TeamRunRecord(run_id="paused", team_id="team", status=RunStatus.paused),
    ],
    ids=["agent", "team"],
)
def test_prior_calls_follow_live_copies_but_are_not_stored(record: RunRecord | TeamRunRecord) -> None:
    """Live resumes retain predecessors without copying them into the stored attempt."""
    call = ProviderCall(
        provider_attempt_id="prior",
        provider="OpenAI",
        model_id="priced",
        started_at=0,
        duration_ms=1,
        outcome="completed",
    )
    paused = replace(record, prior_provider_calls=Decoded((call,), False))

    assert resumed_record(paused).prior_provider_calls == Decoded((call,), False)
    stored = paused.to_dict()
    assert "prior_provider_calls" not in stored
    assert type(record).from_dict(stored).prior_provider_calls == Decoded(())


def test_predecessor_integrity_only_affects_the_turn_quote() -> None:
    """A replacement can have exact own spend while its turn quote is a lower bound."""
    tokens = TokenCounts(input_tokens=100).with_totals()
    call = ProviderCall(
        provider_attempt_id="prior",
        provider="OpenAI",
        model_id="priced",
        started_at=0,
        duration_ms=1,
        outcome="completed",
        tokens=tokens,
        cost_usd=0.01,
    )
    predecessor = RunRecord(
        run_id="prior",
        metrics=RunMetrics(tokens=tokens),
        metadata={PROVIDER_CALLS_INCOMPLETE: True},
        provider_calls=[call],
    )
    current = RunRecord(
        run_id="next",
        model_provider="OpenAI",
        model="priced",
        metrics=RunMetrics(tokens=tokens),
        metadata=with_prior_usage(None, carry_usage(predecessor)),
        provider_calls=[replace(call, provider_attempt_id="next")],
        prior_provider_calls=carry_provider_calls(predecessor),
    )
    own = project_turn_usage(current, Config(), scope="own_run")
    turn = project_turn_usage(current, Config(), scope="turn")
    assert (own.cost_usd, own.cost_unknown) == (0.01, False)
    assert (turn.cost_usd, turn.cost_unknown) == (0.02, True)


def test_unpriced_subagent_cost_is_visible_live_and_after_recovery() -> None:
    """A missing child price survives projection of a retained run after the receiving context is gone."""
    telemetry = TurnTelemetry(Config(), None, None)
    with receiving_subagent_cost(SubagentCost()):
        receive_subagent_cost("known", 0.25)
        receive_subagent_cost("unknown", None)
        telemetry.observe(RunRecord(run_id="run"))
    assert telemetry.run is not None
    assert telemetry.run.subagents_cost_usd == Decimal("0.25")
    assert telemetry.run.cost_unknown

    telemetry = TurnTelemetry(Config(), None, None)
    telemetry.observe(RunRecord(run_id="run", metadata={RECEIVED_DELEGATIONS_KEY: ["unknown"]}))
    assert telemetry.run is not None
    assert telemetry.run.cost_unknown


def test_live_duration_does_not_count_resumed_run_twice() -> None:
    """The monotonic start on an approval resume already includes active time spent before it paused."""
    record = RunRecord(run_id="resumed", metrics=RunMetrics(duration=45.0))
    usage = project_turn_usage(record, Config(), scope="turn", live_elapsed_seconds=47.0)
    assert usage.elapsed_seconds == 47.0


@pytest.mark.asyncio
async def test_malformed_predecessor_metrics_do_not_break_prior_call_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Corrupt metrics are logged before the provider-call reader opens any storage."""
    store = Mock()
    logger = Mock()
    monkeypatch.setattr(turn_storage, "logger", logger)
    metadata = {PRIOR_USAGE_BY_RUN_METADATA_KEY: {"previous": {"details": {"model": None}}}}

    assert await prior_provider_calls(store, "session", metadata, include_members=False) == Decoded((), False)
    store.assert_not_called()
    logger.exception.assert_called_once_with("prior_provider_calls_unavailable", session_id="session")
