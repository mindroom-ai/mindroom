"""The ``io.mindroom.ai_run`` metadata a team reply publishes: the leader's identity and the whole team's usage.

Providers are scripted at the team runtime seam (``tests/team_turn_helpers.py``), so the usage comes from the
records the leader's and the member's runs stored.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.ai_runtime import queued_message_signal_context
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import TEAM_MEMBERS_CONTENT_KEY, resolve_runtime_paths
from mindroom.llm.errors import ProviderError
from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.mid_turn import MidTurnMode
from mindroom.providers.registry import build_model_provider
from mindroom.reply_ai_run_progress import ReplyAiRunProgress
from mindroom.response_lifecycle import _Conversation
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.run_telemetry import project_run_telemetry
from mindroom.teams.attempt import TeamAttempt
from mindroom.teams.envelope import detached_team_budget_quote
from mindroom.teams.presentation import TeamStreamPresentation
from mindroom.tool_system.events import FailedReply
from mindroom.usage.turn import project_turn_usage, turn_budget_quote
from tests.fakes.scripted_model import Await, ScriptStep, answer, calls, tool_call, usage
from tests.team_turn_helpers import (
    PROBE_TOOL,
    REQUESTER_ID,
    ProbeToolkit,
    TeamTurn,
    authored_team_config,
    build_team_turn,
    registered_probe,
)
from tests.teams.squad import resolved_members, scripted, team_spec

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence
    from pathlib import Path

    from mindroom.response_turn import CompletedAttempt


@pytest.fixture(autouse=True)
def probe() -> Iterator[type[ProbeToolkit]]:
    """Register the probe toolkit the member's config names."""
    with registered_probe() as toolkit:
        yield toolkit


def _team(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    leader: Sequence[Sequence[ScriptStep]],
    general: Sequence[Sequence[ScriptStep]],
    team_name: str | None = None,
) -> TeamTurn:
    """Build a team of ``general`` on ``general-model``, led on ``default``."""
    authored = authored_team_config(
        {
            "general": {
                "display_name": "GeneralAgent",
                "role": "Answers.",
                "model": "general-model",
                "tools": [PROBE_TOOL],
            },
        },
        teams={team_name: {"display_name": "Dev Team", "role": "Develop", "agents": ["general"]}}
        if team_name
        else None,
        models=("default", "general-model"),
    )
    return build_team_turn(
        tmp_path,
        monkeypatch,
        authored,
        members=("general",),
        team_name=team_name,
        scripts={"default": leader, "general-model": general},
    )


def _delegate(metrics: Any) -> list[ScriptStep]:  # noqa: ANN401
    return calls(
        tool_call("delegate_task_to_member", "call-team", member_id="general", task="Analyze"),
        metrics=metrics,
    )


@pytest.mark.asyncio
async def test_lazy_team_run_metadata_retains_steer_ending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A team reply keeps its steering marker when run metadata is built outside its signal context."""
    team = _team(tmp_path, monkeypatch, leader=[_delegate(usage(40, 4))], general=[answer("Member answer")])
    queue = _Conversation()
    queue.bind_active_requester(REQUESTER_ID)
    queue.add_waiting_human_message("$steer", text="Use X", requester_id=REQUESTER_ID, mode=MidTurnMode.STEER)
    completed: list[CompletedAttempt] = []

    with queued_message_signal_context(queue):
        await team.respond(on_completed=completed.append)

    [attempt] = completed
    assert attempt.build_run_metadata is not None
    assert attempt.build_run_metadata()[AI_RUN_METADATA_KEY]["ended_for"] == "steer"


@pytest.mark.asyncio
@pytest.mark.parametrize("team_name", [None, "dev_team"], ids=["ad-hoc", "configured"])
async def test_a_team_reply_publishes_the_leader_s_identity_and_the_whole_team_s_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    team_name: str | None,
) -> None:
    """Usage sums the leader's requests and the member's run; the duration stays the leader's, which spans both."""
    team = _team(
        tmp_path,
        monkeypatch,
        team_name=team_name,
        leader=[
            _delegate(usage(500, 70, cache_read_tokens=640, cache_write_tokens=32, reasoning_tokens=24)),
            answer("Team answer", usage(300, 50)),
        ],
        general=[calls(tool_call("touch", "call-touch", label="a"), metrics=usage(200, 30)), answer("Member answer")],
    )
    collector: dict[str, Any] = {}

    text = await team.respond(run_metadata_collector=collector)

    assert "Member answer" in text
    if team_name is None:
        assert collector[TEAM_MEMBERS_CONTENT_KEY] == ["general"]
    else:
        assert TEAM_MEMBERS_CONTENT_KEY not in collector
    payload = collector[AI_RUN_METADATA_KEY]
    assert (payload["version"], payload["run_id"], payload["status"]) == (1, "run-1", "completed")
    assert payload["model"] == {"config": "default", "id": "scripted-model", "provider": "Synthetic"}
    usage_payload = payload["usage"]
    assert (usage_payload["input_tokens"], usage_payload["output_tokens"]) == (1000, 150)
    assert (usage_payload["cache_read_tokens"], usage_payload["cache_write_tokens"]) == (640, 32)
    assert usage_payload["reasoning_tokens"] == 24
    record, [member] = team.stored_runs()
    assert record.metrics is not None
    assert member.metrics is not None
    assert member.metrics.duration
    assert float(usage_payload["duration"]) == pytest.approx(record.metrics.duration)
    # The leader's delegation and the member's call.
    assert payload["tools"] == {"count": 2}


@pytest.mark.asyncio
async def test_a_team_reply_s_context_reads_the_leader_s_last_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The context block shows what the leader's last request held, not the whole team's summed input."""
    team = _team(
        tmp_path,
        monkeypatch,
        leader=[
            _delegate(usage(500, 70, cache_read_tokens=400)),
            answer("Team answer", usage(650, 50, cache_read_tokens=600)),
        ],
        general=[calls(tool_call("touch", "call-touch", label="a"), metrics=usage(200, 30)), answer("Member answer")],
    )
    team.config.models["default"].context_window = 10_000
    collector: dict[str, Any] = {}

    await team.respond(run_metadata_collector=collector)

    payload = collector[AI_RUN_METADATA_KEY]
    assert payload["usage"]["input_tokens"] == 1350
    assert payload["context"] == {
        "input_tokens": 650,
        "window_tokens": 10_000,
        "cache_read_input_tokens": 600,
        "uncached_input_tokens": 50,
    }


@pytest.mark.asyncio
async def test_a_failed_team_reply_still_publishes_the_usage_it_was_billed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Billed tokens of a failed turn reach the metadata, with the error status."""

    async def fail() -> None:
        msg = "provider exploded"
        raise ProviderError(msg, provider="Synthetic")

    team = _team(
        tmp_path,
        monkeypatch,
        leader=[_delegate(usage(500, 80)), [Await(fail)]],
        general=[answer("Member answer", usage(300, 50))],
    )
    collector: dict[str, Any] = {}

    text = await team.respond(run_metadata_collector=collector)

    assert "provider exploded" in text
    payload = collector[AI_RUN_METADATA_KEY]
    assert (payload["run_id"], payload["status"]) == ("run-1", "error")
    assert (payload["usage"]["input_tokens"], payload["usage"]["output_tokens"]) == (800, 130)


@pytest.mark.asyncio
async def test_a_team_reply_that_fails_before_its_run_stored_a_record_shows_why_and_seals_error_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team run that fails before storing a record seals terminal error metadata without a run ID or usage."""

    async def fails_before_storing(*_args: object, **_kwargs: object) -> AsyncIterator[object]:
        msg = "team start failed"
        raise ProviderError(msg, provider="Synthetic")
        yield  # pragma: no cover - unreachable, keeps this an async generator

    team = _team(tmp_path, monkeypatch, leader=[answer("Unused")], general=[answer("Unused")])
    monkeypatch.setattr("mindroom.teams.leader.run_team", fails_before_storing)
    collector: dict[str, Any] = {}

    text = await team.respond(run_metadata_collector=collector)

    assert text == "[Team (GeneralAgent)] ⚠️ team start failed"
    assert collector == {
        AI_RUN_METADATA_KEY: {
            "version": 1,
            "status": "error",
            "error": {
                "kind": "runtime_error",
                "title": "Reply failed",
                "summary": "team start failed",
                "retryable": False,
                "provider": "Synthetic",
                "fallback": "[Team (GeneralAgent)] ⚠️ team start failed",
            },
        },
    }


@pytest.mark.asyncio
async def test_a_team_setup_value_error_redacts_secrets_in_reply_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team setup ValueError redacts credentials in both FailedReply.text and ai_run.error.fallback."""
    api_key = "sk-ant-api03-supersecret1234567890"
    bearer_value = "bearer-credential-987654321"

    async def fail_resolve(*_args: object, **_kwargs: object) -> object:
        msg = f"Team setup failed with {api_key} and Bearer {bearer_value}"
        raise ValueError(msg)

    team = _team(tmp_path, monkeypatch, leader=[answer("Unused")], general=[answer("Unused")])
    monkeypatch.setattr("mindroom.teams.envelope.resolve_team_members", fail_resolve)
    collector: dict[str, Any] = {}

    [failed] = await team.stream(run_metadata_collector=collector)

    assert isinstance(failed, FailedReply)
    assert api_key not in failed.text
    assert bearer_value not in failed.text
    expected_text = "Team setup failed with [redacted] and Bearer [redacted]"
    assert failed.text == expected_text
    assert collector == {
        AI_RUN_METADATA_KEY: {
            "version": 1,
            "status": "error",
            "error": {
                "kind": "runtime_error",
                "title": "Reply failed",
                "summary": expected_text,
                "retryable": False,
                "fallback": expected_text,
            },
        },
    }


def test_a_team_reply_on_priced_models_publishes_its_cost_at_each_model_s_prices(tmp_path: Path) -> None:
    """The metadata every team reply and team resume publishes prices the leader and each member at its own model."""
    config = Config(
        models={
            "leader": ModelConfig(
                provider="openai",
                id="gpt-6.1-sol",
                api_key="key",
                pricing=ModelPricing(input=2, output=8),
            ),
            "member": ModelConfig(
                provider="anthropic",
                id="claude-opus-5-6",
                api_key="key",
                pricing=ModelPricing(
                    input=5,
                    output=25,
                    tiers=[
                        ModelPricingTier(above_input_tokens=999, input=10, output=50),
                    ],
                ),
            ),
        },
    )
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )

    leader_model = build_model_provider(config, paths, "leader").identity
    member_model = build_model_provider(config, paths, "member").identity
    leader_metrics, member_metrics = RunMetrics(), RunMetrics()
    leader_usage = MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=10))
    leader_metrics.add(leader_usage, model_id=leader_model.id, provider=leader_model.provider)
    member_usage = MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=100))
    member_metrics.add(member_usage, model_id=member_model.id, provider=member_model.provider)
    leader = TeamRunRecord(
        run_id="run-1",
        session_id="session-1",
        team_id="team",
        status=RunStatus.completed,
        model=leader_model.id,
        model_provider=leader_model.provider,
        metrics=leader_metrics,
    )
    leader.ended_member_runs = [
        RunRecord(
            run_id="member-run",
            session_id="session-1",
            agent_id="general",
            status=RunStatus.completed,
            model=member_model.id,
            model_provider=member_model.provider,
            metrics=member_metrics,
            provider_calls=[
                ProviderCall(
                    provider_attempt_id="member-request",
                    provider=member_model.provider,
                    model_id=member_model.id,
                    outcome="completed",
                    started_at=1,
                    duration_ms=1,
                    tokens=member_usage.tokens,
                    request_tokens=(member_usage.tokens,),
                ),
            ],
        ),
    ]
    attempt = TeamAttempt(
        run_id="run-1",
        members=resolved_members({"general": "GeneralAgent"}),
        team=team_spec("team", "Team", scripted("leader-model"), "You lead the team.", ()),
        presentation=TeamStreamPresentation.new(["general"], ["GeneralAgent"], show_tool_calls=False),
        team_name="team",
        configured_team_name=None,
        runtime_model_name="leader",
        prepared_history=None,
    )
    attempt.records.keep(leader)

    content = attempt.metadata_content(config, session_id="session-1", status=RunStatus.completed)

    # The leader pays base rates, while the member's request qualifies for the long-context rates.
    assert content[AI_RUN_METADATA_KEY]["cost"] == {"usd": "0.01708"}
    assert "cost_unknown" not in content[AI_RUN_METADATA_KEY]
    quote = detached_team_budget_quote(leader, config)
    assert quote is not None
    assert quote(config) == pytest.approx(0.01708)

    # While the same member run is still live, its cumulative snapshot overrides the paused one.
    [member] = leader.ended_member_runs
    live = replace(
        leader,
        ended_member_runs=[replace(member, metrics=None, provider_calls=[])],
        active_member_runs={member.run_id: member},
    )
    progress = ReplyAiRunProgress()
    progress.update_from_run(config, model_name="leader", record=live, messages=leader.messages)
    assert progress.content()[AI_RUN_METADATA_KEY]["cost"] == content[AI_RUN_METADATA_KEY]["cost"]
    assert project_turn_usage(live, config, scope="turn").cost_usd == pytest.approx(0.01708)
    hook = project_run_telemetry(leader, config, model_name="leader", budget_fallback_from=None)
    assert float(hook.cost_usd or 0) == pytest.approx(0.01708)
    assert [call.provider_attempt_id for call in hook.provider_calls] == ["member-request"]
    assert TeamRunRecord.from_dict(live.to_dict()).active_member_runs == {}


@pytest.mark.parametrize(
    ("leader_priced", "attempts_complete", "status", "expected"),
    [
        pytest.param(True, True, RunStatus.completed, 0.002, id="mixed-price"),
        pytest.param(False, True, RunStatus.completed, 0.0, id="unpriced-only"),
        pytest.param(True, False, RunStatus.completed, None, id="incomplete-member-accounting"),
        pytest.param(True, True, RunStatus.cancelled, None, id="cancelled"),
    ],
)
def test_detached_team_budget_counts_unpriced_models_as_zero_only_with_complete_evidence(
    leader_priced: bool,
    attempts_complete: bool,
    status: RunStatus,
    expected: float | None,
) -> None:
    """A missing tariff does not delay the budget increment; missing attempt evidence still does."""
    config = Config(
        models={
            "leader": ModelConfig(
                provider="openai",
                id="leader",
                pricing=ModelPricing(input=2, output=8) if leader_priced else None,
            ),
            "member": ModelConfig(provider="ollama", id="member"),
        },
    )
    tokens = TokenCounts(input_tokens=1_000).with_totals()
    leader_metrics, member_metrics = RunMetrics(), RunMetrics()
    leader_metrics.add(MessageMetrics(tokens=tokens), model_id="leader", provider="OpenAI")
    member_metrics.add(MessageMetrics(tokens=tokens), model_id="member", provider="Ollama")
    member = RunRecord(
        run_id="member",
        status=RunStatus.completed,
        model="member",
        model_provider="Ollama",
        metrics=member_metrics,
        provider_calls=[
            ProviderCall(
                provider_attempt_id="member-request",
                provider="Ollama",
                model_id="member",
                outcome="completed",
                started_at=1,
                duration_ms=1,
                tokens=tokens,
            ),
        ],
        metadata={PROVIDER_CALLS_INCOMPLETE: not attempts_complete},
    )
    record = TeamRunRecord(
        run_id="leader",
        team_id="team",
        status=status,
        model="leader",
        model_provider="OpenAI",
        metrics=leader_metrics,
        ended_member_runs=[member],
    )

    quote = detached_team_budget_quote(record, config)
    assert quote is not None
    assert quote(config) == (None if expected is None else pytest.approx(expected))
    assert project_turn_usage(record, config, scope="turn").cost_unknown  # Reporting still marks unpriced usage.


@pytest.mark.parametrize(
    ("member_model", "cost_unknown", "settled_cost", "expected"),
    [
        pytest.param("unpriced", False, None, 0.002, id="unpriced"),
        pytest.param("unpriced", True, None, 0.002, id="unpriced-cost-unknown"),
        pytest.param("leader", False, None, None, id="priced"),
        pytest.param(None, False, None, None, id="unidentified"),
        pytest.param("unpriced", True, 0.001, None, id="unpriced-with-partial-settled-cost"),
    ],
)
def test_detached_team_budget_when_member_reports_no_usage(
    member_model: str | None,
    cost_unknown: bool,
    settled_cost: float | None,
    expected: float | None,
) -> None:
    """Only an identified member without a tariff or settled spend can omit usage from the budget quote."""
    config = Config(
        models={"leader": ModelConfig(provider="openai", id="leader", pricing=ModelPricing(input=2, output=8))},
    )
    leader_metrics = RunMetrics()
    leader_metrics.add(MessageMetrics(tokens=TokenCounts(input_tokens=1_000)), model_id="leader", provider="OpenAI")
    call = ProviderCall(
        provider_attempt_id="member-request",
        provider="OpenAI",
        model_id=member_model,
        outcome="completed",
        started_at=1,
        duration_ms=1,
        tokens=None,
        cost_usd=settled_cost,
        cost_unknown=cost_unknown,
    )
    record = TeamRunRecord(
        run_id="leader",
        team_id="team",
        status=RunStatus.completed,
        model="leader",
        model_provider="OpenAI",
        metrics=leader_metrics,
        ended_member_runs=[RunRecord(run_id="member", status=RunStatus.completed, provider_calls=[call])],
    )

    quote = detached_team_budget_quote(record, config)
    assert quote is not None
    assert quote(config) == (None if expected is None else pytest.approx(expected))
    telemetry = project_run_telemetry(record, config, model_name="leader", budget_fallback_from=None)
    assert telemetry.cost_unknown
    assert telemetry.provider_calls == (replace(call, cost_unknown=True),)


@pytest.mark.parametrize(
    ("live_rate", "settled", "expected"),
    [(2, 0.25, 0.25), (20, 0.25, 0.02), (None, 0.25, 0.0), (20, None, 0.02)],
    ids=["same-tariff", "changed-tariff", "removed-tariff", "added-tariff"],
)
def test_budget_reprices_only_the_used_tariff(
    live_rate: float | None,
    settled: float | None,
    expected: float,
) -> None:
    """Private spend follows live rates without mutating the generation's settled USD."""
    generation = Config(models={"default": ModelConfig(provider="openai", id="former")})
    if settled is not None:
        generation.models["default"].pricing = ModelPricing(input=2, output=8)
    live = Config(
        models={"default": ModelConfig(provider="openai", id="replacement", pricing=ModelPricing(input=90, output=0))},
    )
    if live_rate is not None:
        live.models["former"] = ModelConfig(
            provider="openai",
            id="former",
            pricing=ModelPricing(input=live_rate, output=8),
        )
    tokens = TokenCounts(input_tokens=1_000)
    attempt = ProviderCall(
        provider_attempt_id="member-dispatch",
        provider="OpenAI",
        model_id="former",
        started_at=1,
        duration_ms=1,
        outcome="completed",
        tokens=tokens,
        cost_usd=settled,
    )
    metrics = RunMetrics()
    metrics.add(MessageMetrics(tokens=tokens), model_id="former", provider="OpenAI")
    member = RunRecord(run_id="member", metrics=metrics, provider_calls=[attempt])
    record = TeamRunRecord(run_id="leader", team_id="team", ended_member_runs=[member])

    quote = turn_budget_quote(record, generation, completed=True)
    assert quote is not None
    assert quote(live) == pytest.approx(expected)
    assert member.provider_calls[0].cost_usd == settled
    assert project_turn_usage(record, generation, scope="turn").cost_usd == settled


def test_budget_pins_fallback_model_identity_for_legacy_counters() -> None:
    """An in-flight alias edit cannot assign unattributed counters to the replacement identity."""
    old = Config(models={"default": ModelConfig(provider="openai", id="old", pricing=ModelPricing(input=5, output=0))})
    new = Config(models={"default": ModelConfig(provider="openai", id="new", pricing=ModelPricing(input=50, output=0))})
    new.models["previous"] = ModelConfig(provider="openai", id="old", pricing=ModelPricing(input=10, output=0))
    record = RunRecord(run_id="run", model_name="default", metrics=RunMetrics(tokens=TokenCounts(input_tokens=1_000)))

    quote = turn_budget_quote(record, old, completed=True)
    assert quote is not None
    assert quote(new) == pytest.approx(0.01)
