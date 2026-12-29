"""Read-only retained usage aggregation."""
# ruff: noqa: D103

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import ModelMetrics, RunMetrics, TokenCounts
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.session_storage.agent_storage import create_agent_state_storage, prepare_conversation_database
from mindroom.session_storage.schema import TableNames
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.stats import (
    collect_admin_daily_usage_with_entities,
    collect_admin_usage,
    collect_self_usage,
)
from mindroom.usage.stats_storage import (
    UsageModelMetrics,
    UsageRequestMetrics,
    UsageRunNode,
    UsageSessionRow,
    UsageStorageDiagnostic,
    UsageStorageSource,
)
from tests.session_storage.agno_layout import recorded_owner
from tests.support.sessions import create_agno_2_sessions_db, persist_runs, persist_session, seed_session_metrics
from tests.support.usage import usage_paths

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mindroom.constants import RuntimePaths


def _config() -> Config:
    return Config(
        agents={"code": AgentConfig(display_name="Code"), "other": AgentConfig(display_name="Other")},
        teams={"engineering": TeamConfig(display_name="Engineering", role="Team", agents=["code"])},
        authorization=AuthorizationConfig(
            aliases={"@alice:example.test": ["@telegram-alice:example.test"]},
        ),
    )


def _identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.test",
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session",
    )


def _source(
    *,
    scope: str = "shared_agent",
    agent_name: str | None = "code",
    requester_isolated: bool = False,
) -> UsageStorageSource:
    return UsageStorageSource(
        path=Path("/not-read.db"),
        path_label=f"{scope}/{agent_name or 'team'}.db",
        scope=scope,  # type: ignore[arg-type]
        source_agent_id=agent_name,
        allowed_agent_ids=frozenset({"code", "other"}),
        requester_isolated=requester_isolated,
    )


def _metrics(total_tokens: int = 10) -> Mapping[str, int]:
    return MappingProxyType(
        {"input_tokens": total_tokens - 3, "output_tokens": 3, "total_tokens": total_tokens},
    )


def _run(
    *,
    requester_id: str | None = "@alice:example.test",
    run_id: str | None = "run-1",
    total_tokens: int = 10,
    model_provider: str | None = "openai",
    model: str | None = "gpt-6-astra",
    created_at: float | None = None,
) -> UsageRunNode:
    return UsageRunNode(
        team_id=None,
        requester_id=requester_id,
        run_id=run_id,
        model_provider=model_provider,
        model=model,
        metrics=_metrics(total_tokens),
        created_at=created_at,
    )


def _baseline(metrics: Mapping[str, object], *models: UsageModelMetrics) -> UsageRunNode:
    """Return the row holding what a session's stored totals counted beyond its runs, as layout version 7 keeps it."""
    return UsageRunNode(
        team_id=None,
        requester_id=None,
        run_id="pre_ledger",
        model_provider=None,
        model=None,
        metrics=MappingProxyType(dict(metrics)),
        model_metrics=models,
        kind="pre_ledger",
    )


def _row(
    source: UsageStorageSource,
    *runs: UsageRunNode,
    entity_id: str | None = None,
    row_key: str = "session-1",
    runs_available: bool = True,
    totals_available: bool = True,
) -> UsageSessionRow:
    is_team = source.scope == "team"
    return UsageSessionRow(
        source=source,
        entity_id=entity_id or ("engineering" if is_team else source.source_agent_id or "unknown"),
        entity_kind="team" if is_team else "agent",
        row_key=row_key,
        runs=tuple(runs),
        runs_available=runs_available,
        totals_available=totals_available,
    )


def _model_metrics(
    provider: str | None,
    model: str | None,
    **metrics: int,
) -> UsageModelMetrics:
    return UsageModelMetrics(provider, model, MappingProxyType(metrics))


@pytest.mark.parametrize(
    ("source_scope", "agent_name"),
    [("shared_agent", "code"), ("team", None)],
)
def test_admin_exports_reconciled_cumulative_models_separately_from_retained_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_scope: str,
    agent_name: str | None,
) -> None:
    """A session's run and the usage it had before per-run snapshots add up to exact per-model counters."""
    source = _source(scope=source_scope, agent_name=agent_name)
    session_totals = {
        "input_tokens": 60,
        "output_tokens": 40,
        "total_tokens": 100,
        "cache_read_tokens": 30,
        "cache_write_tokens": 10,
        "reasoning_tokens": 9,
        "audio_input_tokens": 8,
        "audio_output_tokens": 7,
        "audio_total_tokens": 15,
    }
    # What the session's stored totals counted beyond its run, as layout version 7 keeps it: the run's model-a
    # 17/3/20 subtracted from the first model-a entry.
    baseline_models = (
        _model_metrics(
            "provider-a",
            "model-a",
            input_tokens=3,
            output_tokens=7,
            total_tokens=10,
            cache_read_tokens=10,
            cache_write_tokens=4,
            reasoning_tokens=3,
            audio_input_tokens=2,
            audio_output_tokens=1,
            audio_total_tokens=3,
        ),
        _model_metrics(
            "provider-a",
            "model-a",
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            cache_read_tokens=5,
            cache_write_tokens=1,
            reasoning_tokens=2,
            audio_input_tokens=2,
            audio_output_tokens=1,
            audio_total_tokens=3,
        ),
        _model_metrics(
            "provider-b",
            "model-b",
            input_tokens=30,
            output_tokens=20,
            total_tokens=50,
            cache_read_tokens=15,
            cache_write_tokens=5,
            reasoning_tokens=4,
            audio_input_tokens=4,
            audio_output_tokens=5,
            audio_total_tokens=9,
        ),
    )
    baseline_totals = {
        "input_tokens": 43,
        "output_tokens": 37,
        "total_tokens": 80,
        "cache_read_tokens": 30,
        "cache_write_tokens": 10,
        "reasoning_tokens": 9,
        "audio_input_tokens": 8,
        "audio_output_tokens": 7,
        "audio_total_tokens": 15,
    }
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(total_tokens=20, model_provider="provider-a", model="model-a"),
                    _baseline(baseline_totals, *baseline_models),
                ),
            ),
        },
    )

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path)).to_dict()

    assert payload["totals"] == session_totals
    assert payload["model_breakdown"] == [
        {
            "provider": "provider-a",
            "model": "model-a",
            "totals": {
                "input_tokens": 17,
                "output_tokens": 3,
                "total_tokens": 20,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
                "audio_input_tokens": 0,
                "audio_output_tokens": 0,
                "audio_total_tokens": 0,
            },
            "run_count": 1,
        },
    ]
    assert payload["cumulative_model_breakdown"] == [
        {
            "provider": "provider-a",
            "model": "model-a",
            "totals": {
                "input_tokens": 30,
                "output_tokens": 20,
                "total_tokens": 50,
                "cache_read_tokens": 15,
                "cache_write_tokens": 5,
                "reasoning_tokens": 5,
                "audio_input_tokens": 4,
                "audio_output_tokens": 2,
                "audio_total_tokens": 6,
            },
            "session_count": 1,
        },
        {
            "provider": "provider-b",
            "model": "model-b",
            "totals": {
                "input_tokens": 30,
                "output_tokens": 20,
                "total_tokens": 50,
                "cache_read_tokens": 15,
                "cache_write_tokens": 5,
                "reasoning_tokens": 4,
                "audio_input_tokens": 4,
                "audio_output_tokens": 5,
                "audio_total_tokens": 9,
            },
            "session_count": 1,
        },
    ]
    assert payload["breakdown"][0]["cumulative_model_breakdown"] == payload["cumulative_model_breakdown"]
    assert payload["cumulative_model_coverage"]["unavailable_sources"] == 0
    assert "retained sessions" in payload["cumulative_model_coverage"]["note"]
    assert "cumulative_model_breakdown" not in payload["user_breakdown"][0]


@pytest.mark.parametrize(
    "model_metrics",
    [
        (),
        None,
        (_model_metrics("provider-a", "model-a", total_tokens=-1),),
        (_model_metrics("provider-a", "model-a", total_tokens=5),),
    ],
    ids=["absent", "malformed", "negative", "unreconciled"],
)
def test_admin_keeps_cumulative_totals_under_unknown_when_model_detail_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_metrics: tuple[UsageModelMetrics, ...] | None,
) -> None:
    """Unusable attribution of a session's usage row cannot discard its totals or the other rows' models."""
    source = _source()
    baseline = replace(_baseline(_metrics(80)), model_metrics=model_metrics)
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _run(total_tokens=20), baseline),)})

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path)).to_dict()

    assert payload["totals"]["total_tokens"] == 100
    assert payload["model_breakdown"][0]["totals"]["total_tokens"] == 20
    assert [
        (row["provider"], row["model"], row["totals"]["total_tokens"]) for row in payload["cumulative_model_breakdown"]
    ] == [
        ("unknown", "unknown", 80),
        ("openai", "gpt-6-astra", 20),
    ]
    assert payload["cumulative_model_breakdown"][0] == {
        "provider": "unknown",
        "model": "unknown",
        "totals": {
            "input_tokens": 77,
            "output_tokens": 3,
            "total_tokens": 80,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
            "audio_input_tokens": 0,
            "audio_output_tokens": 0,
            "audio_total_tokens": 0,
        },
        "session_count": 1,
    }
    assert payload["cumulative_model_coverage"]["unavailable_sources"] == 1


def test_admin_attributes_cumulative_usage_beside_a_model_that_reported_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose requests reported no usage, such as a reply stopped before usage arrived, adds nothing."""
    source = _source()
    baseline = _baseline(
        _metrics(80),
        _model_metrics("provider-a", "model-a"),
        _model_metrics("provider-b", "model-b", **dict(_metrics(80))),
    )
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _run(total_tokens=20), baseline),)})

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path)).to_dict()

    assert [
        (entry["provider"], entry["model"], entry["totals"]["total_tokens"])
        for entry in payload["cumulative_model_breakdown"]
    ] == [("provider-b", "model-b", 80), ("openai", "gpt-6-astra", 20)]
    assert payload["cumulative_model_coverage"]["unavailable_sources"] == 0


@pytest.mark.parametrize("stored_models", [{"model-a": 10}, {"model-a": 7}], ids=["contradictory", "unreconciled"])
def test_ledger_attribution_wins_over_contradictory_stored_attribution(
    tmp_path: Path,
    stored_models: dict[str, int],
) -> None:
    """Runs of model B under totals an earlier release stored for model A report B and the rest as unknown.

    That release reported model A's 10, or 10 under unknown when its details did not reconcile.
    """
    paths = usage_paths(tmp_path)
    storage = create_agent_state_storage("code", paths.storage_root / "agent_state" / "agents" / "code")
    run = RunRecord(
        run_id="b",
        user_id="@alice:example.test",
        model_provider="provider-b",
        model="model-b",
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=8, total_tokens=8)),
    )
    persist_session(storage, ConversationSession(kind="agent", session_id="session-1", owner_id="code", runs=[run]))
    models = [
        {"input_tokens": tokens, "total_tokens": tokens, "id": model, "provider": "provider-a"}
        for model, tokens in stored_models.items()
    ]
    seed_session_metrics(storage, "session-1", {"input_tokens": 10, "total_tokens": 10, "details": {"model": models}})

    report = collect_admin_usage(config=Config(agents={"code": AgentConfig(display_name="Code")}), runtime_paths=paths)

    assert report.totals.total_tokens == 10
    assert [(row.model_provider, row.model, row.totals.total_tokens) for row in report.cumulative_model_breakdown] == [
        ("provider-b", "model-b", 8),
        ("unknown", "unknown", 2),
    ]
    assert report.cumulative_model_coverage.unavailable_sources == 1


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    sources: tuple[UsageStorageSource | UsageStorageDiagnostic, ...],
    rows: dict[str, tuple[UsageSessionRow | UsageStorageDiagnostic, ...]],
    calls: list[str] | None = None,
) -> None:
    monkeypatch.setattr("mindroom.usage.stats.discover_self_usage_sources", lambda **_: sources)
    monkeypatch.setattr("mindroom.usage.stats.discover_admin_usage_sources", lambda **_: sources)

    def iter_rows(
        source: UsageStorageSource,
        *,
        since: float | None = None,
    ) -> Iterator[UsageSessionRow | UsageStorageDiagnostic]:
        del since
        if calls is not None:
            calls.append(source.path_label)
        yield from rows.get(source.path_label, ())

    monkeypatch.setattr("mindroom.usage.stats.iter_usage_storage_rows", iter_rows)


@pytest.mark.parametrize("include_daily", [False, True])
def test_admin_groups_canonical_users_and_models_without_counting_duplicate_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_daily: bool,
) -> None:
    source = _source()
    first_day = datetime(2026, 9, 14, 23, 59, 59, tzinfo=UTC).timestamp()
    second_day = datetime(2026, 9, 15, tzinfo=UTC).timestamp()
    cached = replace(
        _run(run_id="cached", created_at=first_day),
        metrics=MappingProxyType({**_metrics(10), "cache_read_tokens": 6, "cache_write_tokens": 1}),
    )
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    cached,
                    cached,
                    _run(
                        requester_id="@telegram-alice:example.test",
                        run_id="alias",
                        total_tokens=20,
                        model="other-model",
                        created_at=second_day,
                    ),
                    _run(requester_id="@bob:example.test", run_id="bob", total_tokens=15, created_at=first_day),
                    _run(requester_id=None, run_id="unattributed", total_tokens=5, created_at=first_day),
                    _baseline(_metrics(40)),
                ),
            ),
        },
    )

    payload = collect_admin_usage(
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        include_daily=include_daily,
    ).to_dict()

    users = payload["user_breakdown"]
    assert [row["user_id"] for row in users] == ["@alice:example.test", "@bob:example.test", None]
    assert [row["totals"]["total_tokens"] for row in users] == [30, 15, 5]
    assert users[0]["run_count"] == 2
    assert users[0]["totals"]["cache_read_tokens"] == 6
    assert users[0]["totals"]["cache_write_tokens"] == 1
    assert [(row["model"], row["totals"]["total_tokens"]) for row in users[0]["model_breakdown"]] == [
        ("other-model", 20),
        ("gpt-6-astra", 10),
    ]
    assert payload["totals"]["total_tokens"] == 100
    assert "retained top-level runs" in payload["user_coverage"]["note"]
    assert "null" in payload["user_coverage"]["note"]
    if include_daily:
        alice_days = users[0]["daily_breakdown"]
        assert [(day["date"], day["run_count"], day["totals"]["total_tokens"]) for day in alice_days] == [
            ("2026-09-14", 1, 10),
            ("2026-09-15", 1, 20),
        ]
        assert alice_days[0]["totals"]["input_tokens"] == 7
        assert alice_days[0]["totals"]["output_tokens"] == 3
        assert alice_days[0]["totals"]["cache_read_tokens"] == 6
        assert alice_days[0]["totals"]["cache_write_tokens"] == 1
        assert alice_days[0]["model_breakdown"] == [users[0]["model_breakdown"][1]]
        assert alice_days[1]["model_breakdown"] == [users[0]["model_breakdown"][0]]
        assert [(day["date"], day["totals"]["total_tokens"]) for day in users[1]["daily_breakdown"]] == [
            ("2026-09-14", 15),
        ]
        assert [(day["date"], day["totals"]["total_tokens"]) for day in users[2]["daily_breakdown"]] == [
            ("2026-09-14", 5),
        ]
        assert [
            (day["date"], day["run_count"], day["totals"]["total_tokens"]) for day in payload["daily_breakdown"]
        ] == [
            ("2026-09-14", 3, 30),
            ("2026-09-15", 1, 20),
        ]
    else:
        assert all("daily_breakdown" not in user for user in users)


@pytest.mark.parametrize("include_daily", [False, True])
def test_entity_requesters_group_the_same_retained_runs_as_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_daily: bool,
) -> None:
    shared = _source()
    private = _source(scope="private_agent", requester_isolated=True)
    other = _source(agent_name="other")
    created_at = datetime(2026, 9, 15, tzinfo=UTC).timestamp()
    alice = _run(run_id="alice", total_tokens=10, created_at=created_at)
    _wire(
        monkeypatch,
        (shared, private, other),
        {
            shared.path_label: (
                _row(
                    shared,
                    alice,
                    alice,
                    _run(requester_id="@telegram-alice:example.test", run_id="alias", total_tokens=20),
                    _run(requester_id="@bob:example.test", run_id="bob", total_tokens=15),
                    _run(requester_id=None, run_id="unknown", total_tokens=5),
                    _baseline(_metrics(90)),
                ),
            ),
            private.path_label: (
                _row(private, _run(requester_id="@bob:example.test", total_tokens=11), _baseline(_metrics(29))),
            ),
            other.path_label: (_row(other, _run(total_tokens=7), _baseline(_metrics(93))),),
        },
    )

    payload = collect_admin_usage(
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        include_daily=include_daily,
    ).to_dict()
    code, other_entity = payload["breakdown"]
    assert (code["key"], code["totals"]["total_tokens"], code["session_count"]) == ("code", 190, 2)
    assert (code["retained_run_totals"]["total_tokens"], code["run_count"]) == (61, 5)
    users = code["user_breakdown"]
    assert [(user["user_id"], user["totals"]["total_tokens"], user["run_count"]) for user in users] == [
        ("@alice:example.test", 30, 2),
        ("@bob:example.test", 26, 2),
        (None, 5, 1),
    ]
    assert users[0]["model_breakdown"][0]["totals"]["total_tokens"] == 30
    assert (other_entity["key"], other_entity["run_count"]) == ("other", 1)
    assert other_entity["user_breakdown"][0]["totals"]["total_tokens"] == 7
    assert payload["totals"]["total_tokens"] == 290
    if include_daily:
        assert [
            (day["date"], day["run_count"], day["totals"]["total_tokens"]) for day in users[0]["daily_breakdown"]
        ] == [("2026-09-15", 1, 10)]
        assert users[1]["daily_breakdown"] == []
    else:
        assert all("daily_breakdown" not in user for user in users)


def test_daily_usage_groups_utc_dates_and_deduplicates_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source()
    team = _source(scope="team", agent_name=None)
    before_midnight = replace(
        _run(created_at=datetime(2026, 9, 14, 23, 59, 59, tzinfo=UTC).timestamp()),
        metrics=MappingProxyType({**_metrics(), "cache_read_tokens": 4, "reasoning_tokens": 2}),
    )
    after_midnight = _run(
        run_id="later",
        total_tokens=20,
        created_at=datetime(2026, 9, 15, tzinfo=UTC).timestamp(),
    )
    _wire(
        monkeypatch,
        (source, team),
        {
            source.path_label: (
                _row(source, after_midnight, before_midnight, before_midnight, _baseline(_metrics(60))),
                _row(source, before_midnight, _baseline(_metrics(60)), row_key="session-2"),
            ),
            team.path_label: (_row(team, after_midnight, _baseline(_metrics(80))),),
        },
    )
    config = _config()
    config.timezone = "America/Los_Angeles"

    payload = collect_admin_usage(config=config, runtime_paths=usage_paths(tmp_path), include_daily=True).to_dict()

    assert [(row["date"], row["totals"]["total_tokens"], row["run_count"]) for row in payload["daily_breakdown"]] == [
        ("2026-09-14", 20, 2),
        ("2026-09-15", 40, 2),
    ]
    assert payload["daily_breakdown"][0]["totals"] == {
        "input_tokens": 14,
        "output_tokens": 6,
        "total_tokens": 20,
        "cache_read_tokens": 8,
        "cache_write_tokens": 0,
        "reasoning_tokens": 4,
        "audio_input_tokens": 0,
        "audio_output_tokens": 0,
        "audio_total_tokens": 0,
    }
    assert payload["totals"]["total_tokens"] == 270
    assert payload["daily_coverage"]["scanned_sources"] == 2
    assert payload["daily_coverage"]["unavailable_sources"] == 0
    assert "UTC" in payload["daily_coverage"]["note"]
    assert "retained top-level runs" in payload["daily_coverage"]["note"]


def test_admin_usage_since_reads_only_runs_from_that_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source()
    calls: list[str] = []
    september = _run(run_id="sept", created_at=datetime(2026, 9, 15, tzinfo=UTC).timestamp())
    october = _run(run_id="oct", total_tokens=20, created_at=datetime(2026, 10, 2, tzinfo=UTC).timestamp())
    since = datetime(2026, 10, 1, tzinfo=UTC).timestamp()

    def iter_rows(
        source: UsageStorageSource,
        *,
        since: float | None = None,
    ) -> Iterator[UsageSessionRow | UsageStorageDiagnostic]:
        calls.append(str(since))
        runs = (
            (september, october)
            if since is None
            else tuple(run for run in (september, october) if run.created_at >= since)
        )
        yield _row(source, *runs)

    monkeypatch.setattr("mindroom.usage.stats.discover_admin_usage_sources", lambda **_: (source,))
    monkeypatch.setattr("mindroom.usage.stats.iter_usage_storage_rows", iter_rows)

    payload = collect_admin_usage(
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        include_daily=True,
        since=since,
    ).to_dict()

    assert calls == [str(since)]
    (user,) = payload["user_breakdown"]
    assert [row["date"] for row in user["daily_breakdown"]] == ["2026-10-02"]


def test_dated_admin_usage_totals_are_the_dated_ledger_rows(tmp_path: Path) -> None:
    """A dated admin report totals the usage rows written in range, per entity, not only per user and day."""
    paths = usage_paths(tmp_path)
    storage = create_agent_state_storage("code", paths.storage_root / "agent_state" / "agents" / "code")
    september = int(datetime(2026, 9, 15, tzinfo=UTC).timestamp())
    october = int(datetime(2026, 10, 2, tzinfo=UTC).timestamp())
    for session_id, created_at, total_tokens in (("september", september, 7), ("october", october, 20)):
        persist_session(
            storage,
            ConversationSession(
                kind="agent",
                session_id=session_id,
                owner_id="code",
                runs=[
                    RunRecord(
                        run_id=session_id,
                        user_id="@alice:example.test",
                        model_provider="openai",
                        model="gpt-6-astra",
                        created_at=created_at,
                        metrics=RunMetrics(tokens=TokenCounts(input_tokens=total_tokens, total_tokens=total_tokens)),
                    ),
                ],
            ),
        )
    with storage.transaction(write=True) as connection:
        connection.execute(
            "UPDATE code_sessions_usage SET usage_data = json_set(usage_data, '$.updated_at', json_extract(usage_data, "
            "'$.created_at'))",
        )

    report = collect_admin_usage(
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        include_daily=True,
        since=datetime(2026, 10, 1, tzinfo=UTC).timestamp(),
    )

    # The other scanned source is agent `other`'s absent database.
    assert (report.totals.total_tokens, report.session_count, report.coverage.unavailable_sources) == (20, 1, 1)
    [entity] = report.breakdown
    assert (entity.key, entity.totals.total_tokens, entity.session_count) == ("code", 20, 1)
    assert (entity.retained_run_totals.total_tokens, entity.run_count) == (20, 1)
    assert [(row.model, row.totals.total_tokens, row.session_count) for row in report.cumulative_model_breakdown] == [
        ("gpt-6-astra", 20, 1),
    ]
    assert report.cumulative_model_coverage.unavailable_sources == 1
    assert [(day.date, day.totals.total_tokens) for day in report.daily_breakdown] == [("2026-10-02", 20)]


@pytest.mark.parametrize("private", [False, True])
def test_daily_self_usage_keeps_requester_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
) -> None:
    source = _source(scope="private_agent" if private else "shared_agent", requester_isolated=private)
    timestamp = datetime(2026, 9, 15, tzinfo=UTC).timestamp()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(requester_id="@telegram-alice:example.test", created_at=timestamp),
                    _run(requester_id=None if private else "@bob:example.test", run_id="other", created_at=timestamp),
                    _baseline(_metrics(80)),
                ),
            ),
        },
    )

    payload = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
        include_daily=True,
    ).to_dict()

    assert len(payload["daily_breakdown"]) == 1
    assert payload["daily_breakdown"][0]["totals"]["total_tokens"] == (20 if private else 10)
    assert payload["daily_breakdown"][0]["run_count"] == (2 if private else 1)
    assert payload["totals"]["total_tokens"] == (100 if private else 10)
    assert payload["daily_coverage"]["unavailable_sources"] == 0
    assert "user_breakdown" not in payload
    assert "@bob" not in str(payload)


@pytest.mark.parametrize("created_at", [None, float("nan"), float("inf"), 10**100])
def test_daily_usage_skips_undatable_runs_without_losing_other_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    created_at: float | None,
) -> None:
    source = _source()
    unavailable = UsageStorageDiagnostic(path_label="unreadable.db", status="corrupt", detail="database corrupt")
    _wire(
        monkeypatch,
        (source, unavailable),
        {
            source.path_label: (
                _row(
                    source,
                    _run(run_id="dated", created_at=datetime(2026, 9, 15, tzinfo=UTC).timestamp()),
                    _run(run_id="undated", requester_id="@bob:example.test", created_at=created_at),
                    _baseline(_metrics(80)),
                ),
            ),
        },
    )

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path), include_daily=True).to_dict()

    assert payload["daily_breakdown"][0]["totals"]["total_tokens"] == 10
    assert payload["daily_breakdown"][0]["run_count"] == 1
    assert payload["daily_coverage"]["unavailable_sources"] == 2
    assert payload["model_coverage"]["unavailable_sources"] == 1
    assert payload["model_breakdown"][0]["totals"]["total_tokens"] == 20
    assert payload["totals"]["total_tokens"] == 100
    users = {user["user_id"]: user for user in payload["user_breakdown"]}
    assert users["@alice:example.test"]["daily_breakdown"] == payload["daily_breakdown"]
    assert users["@bob:example.test"]["daily_breakdown"] == []
    assert users["@bob:example.test"]["totals"]["total_tokens"] == 10


def test_daily_usage_returns_empty_breakdown_without_retained_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _baseline(_metrics(100))),)})

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path), include_daily=True).to_dict()

    assert payload["daily_breakdown"] == []
    assert payload["daily_coverage"]["scanned_sources"] == 1
    assert payload["totals"]["total_tokens"] == 100


@pytest.mark.parametrize("admin", [False, True])
def test_daily_and_combined_models_use_the_per_model_metrics_details(tmp_path: Path, admin: bool) -> None:
    paths = usage_paths(tmp_path)
    config = Config(agents={"code": AgentConfig(display_name="Code")})
    storage = create_agent_state_storage("code", paths.storage_root / "agent_state" / "agents" / "code")
    first_day = int(datetime(2026, 9, 14, tzinfo=UTC).timestamp())
    metrics = RunMetrics(
        tokens=TokenCounts(
            input_tokens=17,
            output_tokens=7,
            total_tokens=24,
            cache_read_tokens=10,
            cache_write_tokens=3,
        ),
        details={
            "model": [
                ModelMetrics(
                    tokens=TokenCounts(
                        input_tokens=10,
                        output_tokens=4,
                        total_tokens=14,
                        cache_read_tokens=6,
                        cache_write_tokens=2,
                    ),
                    id="model-a",
                    provider="provider-a",
                ),
            ],
            "reasoning_model": [
                ModelMetrics(
                    tokens=TokenCounts(input_tokens=2, output_tokens=1, total_tokens=3, cache_read_tokens=1),
                    id="model-a",
                    provider="provider-a",
                ),
            ],
            "output_model": [
                ModelMetrics(
                    tokens=TokenCounts(
                        input_tokens=5,
                        output_tokens=2,
                        total_tokens=7,
                        cache_read_tokens=3,
                        cache_write_tokens=1,
                    ),
                    id="model-b",
                    provider="provider-b",
                ),
            ],
        },
    )
    totals = {
        "input_tokens": 41,
        "output_tokens": 11,
        "total_tokens": 52,
        "cache_read_tokens": 24,
        "cache_write_tokens": 7,
    }
    persist_session(
        storage,
        ConversationSession(
            kind="agent",
            session_id="session-1",
            owner_id="code",
            runs=[
                RunRecord(
                    run_id="mixed",
                    user_id="@alice:example.test",
                    model_provider="provider-a",
                    model="model-a",
                    created_at=first_day,
                    metrics=metrics,
                ),
                RunRecord(
                    run_id="other-provider",
                    user_id="@alice:example.test",
                    model_provider="other-provider",
                    model="model-a",
                    created_at=first_day,
                    metrics=RunMetrics(
                        tokens=TokenCounts(
                            input_tokens=20,
                            output_tokens=3,
                            total_tokens=23,
                            cache_read_tokens=12,
                            cache_write_tokens=4,
                        ),
                    ),
                ),
                RunRecord(
                    run_id="next-day",
                    user_id="@alice:example.test",
                    model_provider="provider-a",
                    model="model-a",
                    created_at=first_day + 86400,
                    metrics=RunMetrics(
                        tokens=TokenCounts(input_tokens=4, output_tokens=1, total_tokens=5, cache_read_tokens=2),
                    ),
                ),
            ],
        ),
    )

    report = (
        collect_admin_usage(config=config, runtime_paths=paths, include_daily=True)
        if admin
        else collect_self_usage(
            agent_name="code",
            requester_id="@alice:example.test",
            config=config,
            runtime_paths=paths,
            execution_identity=_identity(),
            include_daily=True,
        )
    ).to_dict()

    assert {key: report["totals"][key] for key in totals} == totals
    daily = report["daily_breakdown"]
    assert [(row["date"], row["run_count"]) for row in daily] == [("2026-09-14", 2), ("2026-09-15", 1)]
    assert [
        (row["provider"], row["model"], row["run_count"], row["totals"]["total_tokens"])
        for row in daily[0]["model_breakdown"]
    ] == [
        ("other-provider", "model-a", 1, 23),
        ("provider-a", "model-a", 1, 17),
        ("provider-b", "model-b", 1, 7),
    ]
    assert {key: daily[0]["totals"][key] for key in totals} == {
        "input_tokens": 37,
        "output_tokens": 10,
        "total_tokens": 47,
        "cache_read_tokens": 22,
        "cache_write_tokens": 7,
    }
    assert {key: daily[0]["model_breakdown"][1]["totals"][key] for key in totals} == {
        "input_tokens": 12,
        "output_tokens": 5,
        "total_tokens": 17,
        "cache_read_tokens": 7,
        "cache_write_tokens": 2,
    }
    assert [
        (row["provider"], row["model"], row["run_count"], row["totals"]["total_tokens"])
        for row in report["model_breakdown"]
    ] == [
        ("other-provider", "model-a", 1, 23),
        ("provider-a", "model-a", 2, 22),
        ("provider-b", "model-b", 1, 7),
    ]
    assert report["daily_coverage"]["unavailable_sources"] == 0
    if admin:
        entity = report["breakdown"][0]
        assert entity["run_count"] == 3
        assert {key: entity["retained_run_totals"][key] for key in totals} == totals
        assert entity["user_breakdown"] == report["user_breakdown"]
        assert report["user_breakdown"][0]["run_count"] == 3
        assert report["user_breakdown"][0]["totals"]["total_tokens"] == 52
        assert report["user_breakdown"][0]["model_breakdown"] == report["model_breakdown"]
        assert report["user_breakdown"][0]["daily_breakdown"] == report["daily_breakdown"]


@pytest.mark.parametrize("double_encoded", [False, True])
def test_daily_models_read_real_agno_2_history(tmp_path: Path, double_encoded: bool) -> None:
    paths = usage_paths(tmp_path)
    database = create_agno_2_sessions_db(
        paths.storage_root / "agent_state" / "agents" / "code" / "sessions" / "code.db",
    )
    if not double_encoded:
        with sqlite3.connect(database) as connection:
            runs = connection.execute("SELECT runs FROM code_sessions").fetchone()[0]
            connection.execute("UPDATE code_sessions SET runs = ?", (json.loads(runs),))
    prepare_conversation_database(database, TableNames.of_database(database), recorded_owner(database))

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=paths,
        execution_identity=_identity(),
        include_daily=True,
    ).to_dict()

    assert report["totals"]["total_tokens"] == 12
    assert len(report["daily_breakdown"]) == 1
    day = report["daily_breakdown"][0]
    assert day["date"] == "2023-11-14"
    assert day["run_count"] == 3
    assert day["totals"]["input_tokens"] == 6
    assert day["totals"]["output_tokens"] == 6
    assert day["totals"]["cache_read_tokens"] == 0
    assert day["model_breakdown"] == report["model_breakdown"]
    assert day["model_breakdown"][0]["provider"] == "unknown"
    assert day["model_breakdown"][0]["model"] == "unknown"
    assert day["model_breakdown"][0]["totals"]["total_tokens"] == 12


def test_migration_keeps_valid_usage_beside_a_malformed_counter(tmp_path: Path) -> None:
    """A damaged historical metric must flag incomplete coverage without hiding usable neighbors."""
    paths = usage_paths(tmp_path)
    database = create_agno_2_sessions_db(paths.storage_root / "agent_state/agents/code/sessions/code.db")
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE code_sessions SET runs = ?",
            (
                json.dumps(
                    [
                        {"run_id": "valid", "user_id": "@alice:example.test", "metrics": {"total_tokens": 5}},
                        {
                            "run_id": "broken",
                            "user_id": "@alice:example.test",
                            "metrics": {"total_tokens": {"private": "content"}},
                        },
                    ],
                ),
            ),
        )
    prepare_conversation_database(database, TableNames.of_database(database), recorded_owner(database))

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=paths,
        execution_identity=_identity(),
    ).to_dict()

    assert report["totals"]["total_tokens"] == 5
    assert sum(model["totals"]["total_tokens"] for model in report["model_breakdown"]) == 5
    assert report["coverage"]["unavailable_sources"] == 1
    assert report["model_coverage"]["unavailable_sources"] == 1


@pytest.mark.parametrize(
    "details",
    [
        "invalid",
        {},
        {"model": []},
        {"model": ["invalid"]},
        {"model": [{"id": "model-a", "provider": "provider-a", "total_tokens": -1}]},
        {"model": [{"id": "model-a", "provider": "provider-a", "total_tokens": 5}]},
    ],
)
def test_unusable_model_details_preserve_daily_totals(tmp_path: Path, details: object) -> None:
    paths = usage_paths(tmp_path)
    config = Config(agents={"code": AgentConfig(display_name="Code")})
    storage = create_agent_state_storage("code", paths.storage_root / "agent_state" / "agents" / "code")
    persist_runs(
        storage,
        ConversationSession(kind="agent", session_id="session-1", owner_id="code"),
        RunRecord(
            run_id="run-1",
            user_id="@alice:example.test",
            model_provider="provider-a",
            model="model-a",
            created_at=1_700_000_000,
            metrics=RunMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=8, total_tokens=20)),
        ),
    )
    # The ledger snapshot of an older release may carry model details the reporter cannot use.
    with storage.transaction(write=True) as connection:
        connection.execute(
            "UPDATE code_sessions_usage SET usage_data = json_set(usage_data, '$.metrics.details', json(?))",
            (json.dumps(details),),
        )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=config,
        runtime_paths=paths,
        execution_identity=_identity(),
        include_daily=True,
    ).to_dict()

    assert report["totals"]["total_tokens"] == 20
    day = report["daily_breakdown"][0]
    assert day["totals"]["total_tokens"] == 20
    assert day["model_breakdown"][0]["provider"] == "unknown"
    assert day["model_breakdown"][0]["model"] == "unknown"
    assert day["model_breakdown"][0]["totals"]["total_tokens"] == 20
    assert report["model_coverage"]["unavailable_sources"] == 1
    assert report["daily_coverage"]["unavailable_sources"] == 1


def test_admin_resolves_repeated_requesters_once_per_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source()
    run = _run(requester_id="@telegram-alice:example.test")
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(source, run, row_key="first"),
                _row(source, run, row_key="second"),
            ),
        },
    )
    resolutions: list[str] = []

    def resolve(user_id: str, config: Config, runtime_paths: RuntimePaths) -> str:
        resolutions.append(user_id)
        return resolve_human_requester_alias(user_id, config, runtime_paths)

    monkeypatch.setattr("mindroom.usage.stats.resolve_human_requester_alias", resolve)
    first = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))
    changed_config = _config()
    changed_config.authorization.aliases = {"@bob:example.test": ["@telegram-alice:example.test"]}
    second = collect_admin_usage(config=changed_config, runtime_paths=usage_paths(tmp_path))

    assert first.user_breakdown[0].user_id == "@alice:example.test"
    assert second.user_breakdown[0].user_id == "@bob:example.test"
    assert resolutions == ["@telegram-alice:example.test", "@telegram-alice:example.test"]


def test_self_report_does_not_expose_user_breakdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source()
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _run()),)})
    payload = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    ).to_dict()
    assert "user_breakdown" not in payload
    assert "user_coverage" not in payload
    assert payload["breakdown"] == []


def test_self_usage_is_requester_scoped_and_small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(requester_id="@telegram-alice:example.test", run_id="own"),
                    _run(
                        requester_id="@bob:example.test",
                        run_id="other",
                        total_tokens=50,
                        model="other-model",
                    ),
                ),
            ),
        },
    )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    payload = report.to_dict()
    assert payload["scope"] == "self"
    assert payload["totals"]["total_tokens"] == 10  # type: ignore[index]
    assert payload["session_count"] == 1
    assert payload["breakdown"] == []
    assert payload["model_breakdown"] == [
        {
            "provider": "openai",
            "model": "gpt-6-astra",
            "totals": {
                **_metrics(),
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
                "audio_input_tokens": 0,
                "audio_output_tokens": 0,
                "audio_total_tokens": 0,
            },
            "run_count": 1,
        },
    ]
    assert payload["model_coverage"]["scanned_sources"] == 1  # type: ignore[index]
    assert payload["model_coverage"]["unavailable_sources"] == 0  # type: ignore[index]
    assert "retained top-level runs" in payload["model_coverage"]["note"]  # type: ignore[index]
    assert "window" not in payload
    assert "run_count" not in payload
    assert "first_observed_at" not in payload
    assert "private_agent_breakdown" not in payload
    assert "private_agent_coverage" not in payload


def test_shared_self_reads_each_source_once_for_totals_and_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    calls: list[str] = []
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _run()),)},
        calls,
    )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    assert calls == [source.path_label]
    assert report.totals.total_tokens == 10
    assert report.model_breakdown[0].totals.total_tokens == 10


def test_self_usage_accepts_missing_requester_in_exact_private_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(scope="private_agent", requester_isolated=True)
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _baseline(_metrics())),)})

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    assert report.totals.total_tokens == 10


def test_private_self_usage_counts_usage_from_before_per_run_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(scope="private_agent", requester_isolated=True)
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _run(total_tokens=10), _baseline(_metrics(15))),)},
    )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    assert report.totals.total_tokens == 25
    assert report.session_count == 1
    assert report.model_breakdown[0].totals.total_tokens == 10
    assert report.model_breakdown[0].run_count == 1
    payload = report.to_dict()
    assert "private_agent_breakdown" not in payload
    assert "private_agent_coverage" not in payload


def test_self_usage_marks_missing_shared_requester_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _run(run_id="valid"), _run(requester_id=None)),)},
    )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    assert report.totals.total_tokens == 0
    assert report.coverage.unavailable_sources == 1
    assert report.model_breakdown == ()


def test_shared_self_usage_with_an_unattributed_helper_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared session's helper usage that names no requester may be anyone's, so the own totals are incomplete."""
    source = _source()
    helper = replace(_run(requester_id=None, run_id="compaction", total_tokens=5), kind="compaction_summary")
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _run(), helper),)})

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
    )

    assert report.totals.total_tokens == 10
    assert report.coverage.unavailable_sources == 1


def test_self_usage_rejects_row_with_invalid_own_run_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared self totals, models, and days must agree when an own-run counter is malformed."""
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(run_id="valid", total_tokens=10, created_at=1_700_000_000),
                    _run(run_id="invalid", total_tokens=-1, created_at=1_700_000_001),
                ),
            ),
        },
    )

    report = collect_self_usage(
        agent_name="code",
        requester_id="@alice:example.test",
        config=_config(),
        runtime_paths=usage_paths(tmp_path),
        execution_identity=_identity(),
        include_daily=True,
    )

    assert report.totals.total_tokens == 0
    assert report.session_count == 0
    assert report.model_breakdown == ()
    assert report.daily_breakdown == ()
    assert report.coverage.unavailable_sources == 1
    assert report.model_coverage.unavailable_sources == 1
    assert report.daily_coverage is not None
    assert report.daily_coverage.unavailable_sources == 1


def test_admin_usage_uses_member_inclusive_session_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_source = _source()
    team_source = _source(scope="team", agent_name=None)
    _wire(
        monkeypatch,
        (agent_source, team_source),
        {
            agent_source.path_label: (
                _row(
                    agent_source,
                    _run(total_tokens=7, model_provider="openai", model="gpt-6-astra"),
                    _baseline(_metrics(3)),
                ),
            ),
            team_source.path_label: (
                _row(
                    team_source,
                    _run(total_tokens=5, model_provider="vertexai", model="claude-opus-5"),
                    _baseline(_metrics(25)),
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 40
    assert report.session_count == 2
    assert {(row.key, row.run_count, row.retained_run_totals.total_tokens) for row in report.breakdown} == {
        ("code", 1, 7),
        ("engineering", 1, 5),
    }
    assert all(row.user_breakdown[0].user_id == "@alice:example.test" for row in report.breakdown)
    assert {(row.key, row.totals.total_tokens) for row in report.breakdown} == {
        ("code", 10),
        ("engineering", 30),
    }
    assert [
        (row.model_provider, row.model, row.totals.total_tokens, row.run_count) for row in report.model_breakdown
    ] == [
        ("openai", "gpt-6-astra", 7, 1),
        ("vertexai", "claude-opus-5", 5, 1),
    ]


def test_admin_reads_each_source_once_for_session_and_model_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    calls: list[str] = []
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _run()),)},
        calls,
    )

    collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert calls == [source.path_label]


def test_model_breakdown_groups_runs_and_uses_unknown_for_missing_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(run_id="run-1", total_tokens=8),
                    _run(run_id="run-2", total_tokens=12),
                    _run(run_id="run-3", total_tokens=5, model_provider=None, model=None),
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert [
        (row.model_provider, row.model, row.totals.total_tokens, row.run_count) for row in report.model_breakdown
    ] == [
        ("openai", "gpt-6-astra", 20, 2),
        ("unknown", "unknown", 5, 1),
    ]


def test_model_breakdown_deduplicates_repeated_retained_run_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(run_id="duplicate", total_tokens=8),
                    _run(run_id="duplicate", total_tokens=8),
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert [(row.totals.total_tokens, row.run_count) for row in report.model_breakdown] == [(8, 1)]


def test_model_breakdown_uses_provider_and_model_as_equal_token_tiebreakers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(run_id="z-model", model_provider="zeta", model="alpha"),
                    _run(run_id="a-model", model_provider="alpha", model="zeta"),
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert [(row.model_provider, row.model) for row in report.model_breakdown] == [
        ("alpha", "zeta"),
        ("zeta", "alpha"),
    ]


def test_admin_usage_rejects_unconfigured_entity_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(agent_name="rogue")
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, _baseline(_metrics())),)})

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 0
    assert report.session_count == 0
    assert report.model_breakdown == ()


@pytest.mark.parametrize("baseline", [True, False], ids=["pre-ledger-usage", "runs-only"])
def test_usage_from_before_per_run_snapshots_leaves_request_detail_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    baseline: bool,
) -> None:
    """Requests that reconcile with their run are exported; usage from before per-run snapshots has none."""
    source = _source()
    created_at = datetime(2026, 9, 15, tzinfo=UTC).timestamp()
    run = replace(_run(created_at=created_at), requests=(UsageRequestMetrics(created_at, _metrics()),))
    rows = (run, _baseline(_metrics(5))) if baseline else (run,)
    _wire(monkeypatch, (source,), {source.path_label: (_row(source, *rows),)})

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path), include_requests=True)

    assert [(row.model, row.totals.total_tokens) for row in report.request_breakdown] == [("gpt-6-astra", 10)]
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == int(baseline)
    assert report.totals.total_tokens == (15 if baseline else 10)


def test_a_whole_float_or_digit_string_counter_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows older releases wrote can hold a counter as a whole float or a short digit string; both count."""
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _baseline({"input_tokens": "12", "total_tokens": 12.0})),)},
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert (report.totals.input_tokens, report.totals.total_tokens) == (12, 12)
    assert report.coverage.unavailable_sources == 0


def test_an_invalid_usage_row_marks_the_admin_source_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, _baseline({"total_tokens": -1})),)},
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 0
    assert report.coverage.unavailable_sources == 1


def test_an_invalid_run_counter_keeps_the_other_rows_totals_and_marks_them_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row whose counter is not a count adds nothing, so the session's other rows total, marked incomplete."""
    source = _source()
    invalid_run = UsageRunNode(
        team_id=None,
        requester_id="@alice:example.test",
        run_id="invalid",
        model_provider="openai",
        model="gpt-6-astra",
        metrics=MappingProxyType({"total_tokens": -1}),
    )
    _wire(
        monkeypatch,
        (source,),
        {source.path_label: (_row(source, invalid_run, _baseline(_metrics(20))),)},
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 20
    assert report.coverage.unavailable_sources == 1
    assert report.model_breakdown == ()
    assert report.model_coverage.unavailable_sources == 1

    entity = report.to_dict()["breakdown"][0]
    assert entity["run_count"] == 0
    assert entity["user_breakdown"] == []


def test_an_unreadable_usage_row_keeps_the_other_rows_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot the reader drops marks the totals and models incomplete; the session's readable rows still total."""
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _baseline(_metrics(20)),
                    runs_available=False,
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 20
    assert report.coverage.unavailable_sources == 1
    assert report.cumulative_model_coverage.unavailable_sources == 1
    assert report.model_breakdown == ()
    assert report.model_coverage.unavailable_sources == 1


def test_totals_unavailable_below_the_ledger_totals_version_keep_model_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(
                    source,
                    _run(total_tokens=12),
                    totals_available=False,
                ),
            ),
        },
    )

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 0
    assert report.coverage.unavailable_sources == 1
    assert report.model_breakdown[0].totals.total_tokens == 12
    assert report.model_coverage.unavailable_sources == 0
    entity = report.to_dict()["breakdown"][0]
    assert entity["totals"]["total_tokens"] == 0
    assert entity["session_count"] == 0
    assert entity["retained_run_totals"]["total_tokens"] == 12
    assert entity["run_count"] == 1
    assert entity["user_breakdown"][0]["user_id"] == "@alice:example.test"


def test_admin_usage_reads_every_retained_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    _wire(
        monkeypatch,
        (source,),
        {
            source.path_label: (
                _row(source, _baseline(_metrics()), row_key="session-1"),
                _row(source, _baseline(_metrics()), row_key="session-2"),
            ),
        },
    )
    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path))

    assert report.totals.total_tokens == 20
    assert report.session_count == 2
    assert "truncated" not in report.to_dict()["coverage"]  # type: ignore[operator]


def test_unavailable_source_is_content_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    diagnostic = UsageStorageDiagnostic(path_label="secret/path.db", status="busy", detail="database busy")
    _wire(monkeypatch, (diagnostic,), {})

    payload = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path)).to_dict()

    assert payload["coverage"]["unavailable_sources"] == 1  # type: ignore[index]
    assert "secret" not in str(payload)


def test_collect_admin_daily_usage_with_entities_matches_admin_usage_and_partitions_by_entity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day1 = datetime(2026, 11, 20, 10, 0, tzinfo=UTC).timestamp()
    day2 = datetime(2026, 11, 21, 15, 0, tzinfo=UTC).timestamp()
    code_source = _source(scope="shared_agent", agent_name="code")
    other_source = _source(scope="shared_agent", agent_name="other")
    team_source = _source(scope="team", agent_name=None)
    diagnostic = UsageStorageDiagnostic(path_label="broken.db", status="busy", detail="locked")

    _wire(
        monkeypatch,
        (code_source, other_source, team_source, diagnostic),
        {
            code_source.path_label: (
                _row(
                    code_source,
                    _run(
                        run_id="dup-1",
                        total_tokens=100,
                        model_provider="Anthropic",
                        model="claude-haiku-4-5",
                        created_at=day1,
                    ),
                    _run(
                        run_id="dup-1",
                        total_tokens=100,
                        model_provider="Anthropic",
                        model="claude-haiku-4-5",
                        created_at=day1,
                    ),
                    _run(run_id="run-2", total_tokens=200, model_provider="OpenAI", model="gpt-5.4", created_at=day2),
                    _baseline(_metrics(500)),
                ),
            ),
            # Only an undated run -> omitted from daily_by_entity rather than leaving an empty tuple.
            other_source.path_label: (_row(other_source, _run(run_id="undated", total_tokens=50, created_at=None)),),
            team_source.path_label: (
                _row(
                    team_source,
                    _run(run_id="team-1", total_tokens=300, model_provider="OpenAI", model="gpt-5.4", created_at=day2),
                    entity_id="engineering",
                ),
            ),
        },
    )

    config = _config()
    paths = usage_paths(tmp_path)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_daily=True, since=day1)
    daily, by_entity = collect_admin_daily_usage_with_entities(
        sources=(code_source, other_source, team_source, diagnostic),
        prices={},
        since=day1,
    )

    assert daily == report.daily_breakdown
    assert set(by_entity) == {"code", "engineering"}
    assert [row.date for row in by_entity["code"]] == ["2026-11-20", "2026-11-21"]
    assert [row.totals.total_tokens for row in by_entity["code"]] == [100, 200]
    assert [row.run_count for row in by_entity["code"]] == [1, 1]
    assert [(row.date, row.totals.total_tokens, row.run_count) for row in by_entity["engineering"]] == [
        ("2026-11-21", 300, 1),
    ]
    # Per-day entity sums equal the overall daily_breakdown on every date.
    for overall in daily:
        entity_rows = [row for rows in by_entity.values() for row in rows if row.date == overall.date]
        assert sum(row.totals.total_tokens for row in entity_rows) == overall.totals.total_tokens
        assert sum(row.run_count for row in entity_rows) == overall.run_count
