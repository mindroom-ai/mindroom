"""Cost completeness in terminal run projections."""

from decimal import Decimal

import pytest

from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import RECEIVED_DELEGATIONS_KEY
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost, receiving_subagent_cost
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.run_telemetry import TurnTelemetry, project_run_telemetry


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


@pytest.mark.parametrize("tokens", [TokenCounts(cache_write_tokens=3), TokenCounts(reasoning_tokens=3), None])
def test_only_billable_unpriced_attempt_usage_marks_cost_unknown(tokens: TokenCounts | None) -> None:
    """Failed attempts are separate from run metrics; only billable counters can make spend incomplete."""
    call = ProviderCall(
        provider_attempt_id="earlier",
        provider="OpenAI",
        model_id="unknown",
        started_at=0,
        duration_ms=1,
        outcome="failed",
        tokens=tokens,
    )
    run = project_run_telemetry(
        RunRecord(run_id="run"),
        Config(),
        model_name=None,
        budget_fallback_from=None,
        earlier_calls=(call,),
    )

    assert run.provider_calls == (call,)
    assert run.cost_unknown is (tokens == TokenCounts(cache_write_tokens=3))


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

    telemetry.observe(RunRecord(run_id="run", metadata={RECEIVED_DELEGATIONS_KEY: ["unknown"]}))
    assert telemetry.run is not None
    assert telemetry.run.cost_unknown
