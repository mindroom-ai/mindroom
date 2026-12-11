"""Request exports preserve provider-call boundaries without retaining content."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, ModelMetrics, RunMetrics, TokenCounts
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.legacy_agno3_schema import AgnoTableNames, agno_runs_sql
from mindroom.session_storage.schema import usage_upsert_sql
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.stats import collect_admin_usage
from tests.support.sessions import persist_runs, seed_session_row

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.store import ConversationStore


def _session() -> ConversationSession:
    """Return the conversation's row; each save gets its own, since a save updates the session it is given."""
    return ConversationSession(kind="agent", session_id="session", owner_id="code")


_FIRST = {
    "input_tokens": 120_000,
    "output_tokens": 6,
    "total_tokens": 120_006,
    "cache_read_tokens": 100,
    "cache_write_tokens": 40,
    "reasoning_tokens": 3,
    "audio_input_tokens": 1,
    "audio_output_tokens": 2,
    "audio_total_tokens": 3,
}
_SECOND = {
    "input_tokens": 130_000,
    "output_tokens": 8,
    "total_tokens": 130_008,
    "cache_read_tokens": 110,
    "cache_write_tokens": 50,
    "reasoning_tokens": 4,
    "audio_input_tokens": 2,
    "audio_output_tokens": 3,
    "audio_total_tokens": 5,
}


def _run() -> RunRecord:
    totals = {name: value + _SECOND[name] for name, value in _FIRST.items()}
    return RunRecord(
        run_id="run-1",
        session_id="session",
        agent_id="code",
        user_id="@alice:example.test",
        metadata={"requester_id": "@alias:example.test", "secret": "private metadata"},
        model_provider="test-provider",
        model="test-model",
        created_at=1_700_000_000,
        content="private output",
        metrics=RunMetrics(
            tokens=TokenCounts(**totals),
            details={"model": [ModelMetrics(tokens=TokenCounts(**totals), id="test-model", provider="test-provider")]},
        ),
        messages=[
            Message(
                role="assistant",
                content="private history",
                from_history=True,
                metrics=MessageMetrics(tokens=TokenCounts(**_FIRST)),
            ),
            Message(role="user", content="private prompt", metrics=MessageMetrics(tokens=TokenCounts(**_FIRST))),
            Message(
                role="assistant",
                content="private first response",
                created_at=1_700_000_001,
                metrics=MessageMetrics(tokens=TokenCounts(**_FIRST)),
                provider_data={"secret": "private provider metadata"},
            ),
            Message(role="tool", content="private tool output", metrics=MessageMetrics(tokens=TokenCounts(**_FIRST))),
            Message(role="assistant", content="private unmetered response"),
            Message(
                role="assistant",
                content="private second response",
                created_at=1_700_000_002,
                metrics=MessageMetrics(tokens=TokenCounts(**_SECOND)),
            ),
        ],
    )


def _usage_runtime(tmp_path: Path) -> tuple[Config, RuntimePaths]:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = Config(
        agents={"code": AgentConfig(display_name="Code")},
        authorization=AuthorizationConfig(aliases={"@alice:example.test": ["@alias:example.test"]}),
    )
    return config, paths


def _usage_store(tmp_path: Path, *runs: RunRecord) -> tuple[Config, RuntimePaths, ConversationStore]:
    """Open the agent's store through the production storage owner and persist ``runs`` as their turns do."""
    config, paths = _usage_runtime(tmp_path)
    storage = create_agent_state_storage("code", tmp_path / "agent_state/agents/code")
    persist_runs(storage, _session(), *runs)
    return config, paths, storage


@pytest.fixture
def request_usage(tmp_path: Path) -> tuple[Config, RuntimePaths, ConversationStore]:
    """Persist real run and session rows through the production storage owner."""
    return _usage_store(tmp_path, _run())


def test_request_projection_survives_repeated_save_without_content(tmp_path: Path) -> None:
    """Saving again replaces projected requests instead of appending or copying conversation data."""
    paused = _run()
    paused.status = RunStatus.paused
    # A paused run saves again when it continues; a finished one never changes.
    _, _, storage = _usage_store(tmp_path, paused, _run())
    with sqlite3.connect(storage.path) as connection:
        payloads = connection.execute("SELECT usage_data FROM code_sessions_usage").fetchall()
    assert len(payloads) == 1
    payload = json.loads(payloads[0][0])
    assert payload.get("requests") == [
        {"created_at": 1_700_000_001, "metrics": _FIRST},
        {"created_at": 1_700_000_002, "metrics": _SECOND},
    ]
    assert "private" not in json.dumps(payload)


def test_request_export_keeps_short_calls_distinct_and_preserves_all_counters(
    request_usage: tuple[Config, RuntimePaths, ConversationStore],
) -> None:
    """A large run must not turn two smaller provider requests into one pricing input."""
    config, paths, _ = request_usage
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    payload = report.to_dict()
    assert report.totals.input_tokens == 250_000
    assert payload["request_breakdown"] == [
        {
            "entity": "code",
            "user_id": "@alice:example.test",
            "provider": "test-provider",
            "model": "test-model",
            "kind": "run",
            "created_at": 1_700_000_001,
            "totals": _FIRST,
        },
        {
            "entity": "code",
            "user_id": "@alice:example.test",
            "provider": "test-provider",
            "model": "test-model",
            "kind": "run",
            "created_at": 1_700_000_002,
            "totals": _SECOND,
        },
    ]
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 0
    assert "run-1" not in json.dumps(payload)
    assert "private" not in json.dumps(payload["request_breakdown"])
    default = collect_admin_usage(config=config, runtime_paths=paths).to_dict()
    assert "request_breakdown" not in default
    assert "request_coverage" not in default


@pytest.mark.parametrize("first_after_midnight", [False, True])
@pytest.mark.parametrize("retained_run", [False, True])
def test_daily_usage_follows_requests_across_midnight_without_counting_extra_replies(
    tmp_path: Path,
    first_after_midnight: bool,
    retained_run: bool,
) -> None:
    """A run's earlier creation date must not pull later provider usage into that day."""
    midnight = int(datetime(2023, 11, 15, tzinfo=UTC).timestamp())
    run = _run()
    assert run.messages is not None
    run.messages[2].created_at = midnight + (10 if first_after_midnight else -10)
    run.messages[5].created_at = midnight + 30
    config, paths, storage = _usage_store(tmp_path, run)
    if not retained_run:
        with sqlite3.connect(storage.path) as connection:
            connection.execute("DELETE FROM code_sessions_log_runs")

    payload = collect_admin_usage(config=config, runtime_paths=paths, include_daily=True).to_dict()
    days = payload["daily_breakdown"]
    expected = (
        [("2023-11-15", 1, {field: _FIRST[field] + _SECOND[field] for field in _FIRST})]
        if first_after_midnight
        else [("2023-11-14", 1, _FIRST), ("2023-11-15", 0, _SECOND)]
    )
    assert [(day["date"], day["run_count"], day["totals"]) for day in days] == expected
    assert payload["user_breakdown"][0]["daily_breakdown"] == days
    assert payload["breakdown"][0]["user_breakdown"][0]["daily_breakdown"] == days
    assert sum(day["run_count"] for day in days) == 1
    assert all(day["model_breakdown"][0]["totals"] == day["totals"] for day in days)


@pytest.mark.parametrize(
    "case",
    ["old", "malformed", "mixed_models", "unknown", "undated", *[f"{field}_mismatch" for field in _FIRST]],
)
def test_unreconciled_request_details_preserve_aggregates_and_mark_coverage(
    request_usage: tuple[Config, RuntimePaths, ConversationStore],
    case: str,
) -> None:
    """Incomplete or ambiguous request facts must never acquire a guessed provider/model."""
    config, paths, storage = request_usage
    with sqlite3.connect(storage.path) as connection:
        payload = json.loads(connection.execute("SELECT usage_data FROM code_sessions_usage").fetchone()[0])
        payload["requests"] = [
            {"created_at": 1_700_086_401, "metrics": dict(_FIRST)},
            {"created_at": 1_700_086_402, "metrics": dict(_SECOND)},
        ]
        if case == "old":
            del payload["requests"]
        elif case.endswith("_mismatch"):
            payload["requests"][0]["metrics"][case.removesuffix("_mismatch")] = 0
        elif case == "malformed":
            payload["requests"][0]["metrics"]["input_tokens"] = {"private": "content"}
        elif case == "mixed_models":
            payload["metrics"]["details"]["model"] = [
                {"id": "first-model", "provider": "test-provider", **_FIRST},
                {"id": "second-model", "provider": "test-provider", **_SECOND},
            ]
        elif case == "unknown":
            del payload["model_provider"]
            del payload["metrics"]["details"]
        elif case == "undated":
            del payload["requests"][0]["created_at"]
        connection.execute("UPDATE code_sessions_usage SET usage_data = ?", (json.dumps(payload),))
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True, include_daily=True)
    assert report.totals.total_tokens == 250_014
    assert [(day.date, day.run_count, day.totals.total_tokens) for day in report.daily_breakdown] == [
        ("2023-11-14", 1, 250_014),
    ]
    assert sum(row.totals.total_tokens for row in report.model_breakdown) == 250_014
    assert report.to_dict()["request_breakdown"] == []
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


def test_a_compaction_summary_stored_with_an_untagged_request_reports_its_model(tmp_path: Path) -> None:
    """A summary row from before its request named its model reports the request under the summary's model."""
    config, paths = _usage_runtime(tmp_path)
    storage = create_agent_state_storage("code", tmp_path / "agent_state/agents/code")
    counters = {"input_tokens": 40, "output_tokens": 4, "total_tokens": 44}
    # The row as compaction summaries stored it before its request named its model.
    stored = {
        "run_id": "compaction:summary",
        "parent_run_id": None,
        "team_id": None,
        "user_id": "@alice:example.test",
        "model_provider": "summary-provider",
        "model": "summary-model",
        "created_at": 1_700_000_500.5,
        "metrics": counters,
        "requests": [{"created_at": 1_700_000_500.5, "metrics": counters}],
        "kind": "compaction_summary",
    }
    seed_session_row(storage, _session())
    with storage.transaction(write=True) as connection:
        connection.execute(
            usage_upsert_sql(storage.names),
            ("session", "compaction:summary", json.dumps(stored)),
        )

    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)

    assert [
        (row["provider"], row["model"], row["kind"], row["totals"]["total_tokens"])
        for row in report.to_dict()["request_breakdown"]
    ] == [("summary-provider", "summary-model", "compaction_summary", 44)]
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 0


def _per_api_snapshot(
    usage_id: str,
    stored: tuple[str, str],
    model: str,
    *,
    tokens: int,
    kind: str = "run",
    details: bool = True,
) -> dict[str, object]:
    """Return a usage row as v2026.10.729 stored it for a model whose usage carried a per-API provider name.

    ``stored`` holds the row's own provider, the route's name for a run, and the per-API name its model was counted
    under; a compaction summary stored no per-model ``details``.
    """
    row_provider, provider = stored
    counters = {"input_tokens": tokens, "total_tokens": tokens}
    model_details = {"details": {"model": [{"id": model, "provider": provider, **counters}]}} if details else {}
    return {
        "run_id": usage_id,
        "parent_run_id": None,
        "team_id": None,
        "user_id": "@alice:example.test",
        "model_provider": row_provider,
        "model": model,
        "created_at": 1_700_000_000 + tokens,
        "metrics": {**counters, **model_details},
        "requests": [
            {"created_at": 1_700_000_000 + tokens, "metrics": counters, "model": model, "model_provider": provider},
        ],
        "kind": kind,
    }


def test_usage_stored_under_a_per_api_provider_name_reports_under_its_route_name(tmp_path: Path) -> None:
    """Usage stored before each route had one provider name adds up with newer usage of the same model."""
    newer = _run()
    assert newer.metrics is not None
    newer.model_provider = "OpenAI"
    newer.model = "gpt-6-luna"
    for message in newer.messages or ():
        if message.metrics.tokens.total_tokens and message.role == "assistant" and not message.from_history:
            message.meta = MessageMeta(model=ModelProvenance("gpt-6-luna", "OpenAI"))
    newer.metrics.details = {
        "model": [ModelMetrics(tokens=newer.metrics.tokens, id="gpt-6-luna", provider="OpenAI")],
    }
    config, paths, storage = _usage_store(tmp_path, newer)
    with storage.transaction(write=True) as connection:
        for snapshot in (
            _per_api_snapshot("chat", ("OpenAI", "OpenAI Chat"), "gpt-6-luna", tokens=1),
            _per_api_snapshot("responses", ("OpenAI", "OpenAI Responses"), "gpt-6-luna", tokens=2),
            _per_api_snapshot(
                "memory_extraction:old",
                ("OpenAI Chat", "OpenAI Chat"),
                "gpt-6-luna",
                tokens=4,
                kind="memory_extraction",
            ),
            _per_api_snapshot(
                "compaction:old",
                ("OpenAI Responses", "OpenAI Responses"),
                "gpt-6-luna",
                tokens=32,
                kind="compaction_summary",
                details=False,
            ),
            _per_api_snapshot("codex", ("OpenAI Codex", "OpenAI Codex Responses"), "gpt-6.1-sol", tokens=8),
            _per_api_snapshot("kimi", ("Kimi", "Kimi Chat"), "k3", tokens=16),
        ):
            connection.execute(usage_upsert_sql(storage.names), ("session", snapshot["run_id"], json.dumps(snapshot)))

    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True).to_dict()

    assert [(row["provider"], row["model"], row["totals"]["total_tokens"]) for row in report["model_breakdown"]] == [
        ("OpenAI", "gpt-6-luna", 250_014 + 1 + 2 + 4 + 32),
        ("Kimi", "k3", 16),
        ("OpenAI Codex", "gpt-6.1-sol", 8),
    ]
    assert {row["provider"] for row in report["request_breakdown"]} == {"OpenAI", "OpenAI Codex", "Kimi"}
    assert len(report["request_breakdown"]) == 2 + 6
    assert report["request_coverage"]["unavailable_sources"] == 0


@pytest.mark.parametrize("retained_run", [False, True])
def test_mixed_model_requests_keep_models_and_actual_dates(
    tmp_path: Path,
    *,
    retained_run: bool,
) -> None:
    """Changing models must not omit request detail or move new usage to the run's original day."""
    run = _run()
    assert run.messages is not None
    assert run.metrics is not None
    run.metrics.details = {
        "model": [
            ModelMetrics(tokens=TokenCounts(**_FIRST), id="first-model", provider="first-provider"),
            ModelMetrics(tokens=TokenCounts(**_SECOND), id="second-model", provider="second-provider"),
        ],
    }
    first_day = int(datetime(2023, 11, 15, tzinfo=UTC).timestamp())
    second_day = int(datetime(2023, 11, 16, tzinfo=UTC).timestamp())
    for message, model_id, provider, metrics, created_at in (
        (run.messages[2], "first-model", "first-provider", _FIRST, first_day + 1),
        (run.messages[5], "second-model", "second-provider", _SECOND, second_day + 1),
    ):
        # What the owned loop stamps on each request's assistant message: its usage and the model that answered.
        message.created_at = created_at
        message.metrics = MessageMetrics(tokens=TokenCounts(**metrics))
        message.provider_data = {"secret": "private provider metadata"}
        message.meta = MessageMeta(model=ModelProvenance(model_id, provider))
    config, paths, storage = _usage_store(tmp_path, run)
    if not retained_run:
        with sqlite3.connect(storage.path) as connection:
            connection.execute("DELETE FROM code_sessions_log_runs")

    payload = collect_admin_usage(
        config=config,
        runtime_paths=paths,
        include_requests=True,
        include_daily=True,
    ).to_dict()
    requests = payload["request_breakdown"]
    assert [(row["provider"], row["model"], row["created_at"], row["totals"]) for row in requests] == [
        ("first-provider", "first-model", first_day + 1, _FIRST),
        ("second-provider", "second-model", second_day + 1, _SECOND),
    ]
    days = payload["daily_breakdown"]
    assert [(day["date"], day["run_count"], day["totals"]) for day in days] == [
        ("2023-11-15", 1, _FIRST),
        ("2023-11-16", 0, _SECOND),
    ]
    assert [(day["model_breakdown"][0]["provider"], day["model_breakdown"][0]["model"]) for day in days] == [
        ("first-provider", "first-model"),
        ("second-provider", "second-model"),
    ]
    assert payload["user_breakdown"][0]["daily_breakdown"] == days
    assert payload["request_coverage"]["unavailable_sources"] == 0
    with sqlite3.connect(storage.path) as connection:
        stored = connection.execute("SELECT usage_data FROM code_sessions_usage").fetchone()[0]
    assert "private" not in stored


@pytest.mark.parametrize("legacy_provider", ["Anthropic", "VertexAI"])
def test_legacy_claude_usage_does_not_hide_a_known_request(tmp_path: Path, legacy_provider: str) -> None:
    """Legacy dispatch totals remain available without suggesting they represent one billable request."""
    created_at = 1_700_000_000
    first = TokenCounts(input_tokens=5_000).with_totals()
    second = TokenCounts(input_tokens=7_000).with_totals()
    run = RunRecord(
        run_id="mixed",
        session_id="session",
        agent_id="code",
        model_provider="OpenAI",
        model="gpt",
        created_at=created_at,
        metrics=RunMetrics(
            tokens=first + second,
            details={
                "model": [
                    ModelMetrics(tokens=first, id="claude", provider=legacy_provider),
                    ModelMetrics(tokens=second, id="gpt", provider="OpenAI"),
                ],
            },
        ),
        messages=[
            Message(
                role="assistant",
                created_at=created_at + offset,
                meta=MessageMeta(model=ModelProvenance(model, provider)),
                metrics=MessageMetrics(tokens=tokens),
            )
            for offset, (model, provider, tokens) in enumerate(
                [("claude", legacy_provider, first), ("gpt", "OpenAI", second)],
                start=1,
            )
        ],
    )
    config, paths, _ = _usage_store(tmp_path, run)

    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True, include_daily=True)

    assert [(row.model_provider, row.model, row.created_at, row.totals) for row in report.request_breakdown] == [
        (legacy_provider, "claude", created_at + 1, first),
        ("OpenAI", "gpt", created_at + 2, second),
    ]
    legacy, known = report.request_breakdown
    assert legacy.to_dict()["unsplit"] is True
    assert "unsplit" not in known.to_dict()
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1
    assert report.daily_breakdown[0].totals == report.totals == first + second


def test_daily_mixed_models_count_run_once_per_model(
    request_usage: tuple[Config, RuntimePaths, ConversationStore],
) -> None:
    """Repeated calls count one run overall and one run for each model used."""
    config, paths, storage = request_usage
    with sqlite3.connect(storage.path) as connection:
        payload = json.loads(connection.execute("SELECT usage_data FROM code_sessions_usage").fetchone()[0])
        payload["metrics"] = {
            "input_tokens": 6,
            "total_tokens": 6,
            "details": {
                "model": [
                    {"id": "first-model", "provider": "test-provider", "input_tokens": 4, "total_tokens": 4},
                    {"id": "second-model", "provider": "test-provider", "input_tokens": 2, "total_tokens": 2},
                ],
            },
        }
        payload["requests"] = [
            {
                "created_at": 1_700_000_000 + tokens,
                "model": model,
                "model_provider": "test-provider",
                "metrics": {"input_tokens": tokens, "total_tokens": tokens},
            }
            for model, tokens in [("first-model", 1), ("second-model", 2), ("first-model", 3)]
        ]
        connection.execute("UPDATE code_sessions_usage SET usage_data = ?", (json.dumps(payload),))
    report = collect_admin_usage(config=config, runtime_paths=paths, include_daily=True)
    day = report.to_dict()["daily_breakdown"][0]
    assert day["run_count"] == 1
    assert day["totals"]["total_tokens"] == 6
    assert [(row["model"], row["run_count"], row["totals"]["total_tokens"]) for row in day["model_breakdown"]] == [
        ("first-model", 1, 4),
        ("second-model", 1, 2),
    ]


@pytest.mark.parametrize("invalid", ["swapped_models", "missing_provider", "malformed_model", "empty_model"])
def test_request_attribution_must_reconcile_per_model(
    request_usage: tuple[Config, RuntimePaths, ConversationStore],
    invalid: str,
) -> None:
    """Correct overall totals cannot justify a wrong or incomplete per-request model."""
    config, paths, storage = request_usage
    with sqlite3.connect(storage.path) as connection:
        payload = json.loads(connection.execute("SELECT usage_data FROM code_sessions_usage").fetchone()[0])
        payload["metrics"]["details"]["model"] = [
            {"id": "first-model", "provider": "test-provider", **_FIRST},
            {"id": "second-model", "provider": "test-provider", **_SECOND},
        ]
        for request, model in zip(payload["requests"], ["first-model", "second-model"], strict=True):
            request.update(model=model, model_provider="test-provider")
        if invalid == "swapped_models":
            payload["requests"][0]["model"] = "second-model"
            payload["requests"][1]["model"] = "first-model"
        elif invalid == "missing_provider":
            del payload["requests"][0]["model_provider"]
        elif invalid == "malformed_model":
            payload["requests"][0]["model"] = {"private": "content"}
        else:
            payload["requests"][0]["model"] = ""
        connection.execute("UPDATE code_sessions_usage SET usage_data = ?", (json.dumps(payload),))
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True, include_daily=True)
    assert report.totals.total_tokens == 250_014
    assert [(day.date, day.totals.total_tokens) for day in report.daily_breakdown] == [("2023-11-14", 250_014)]
    assert report.request_breakdown == ()
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


def test_initial_conversion_imports_available_requests_without_reseeding_old_ledgers(tmp_path: Path) -> None:
    """Initial seeding may use retained messages; an initialized ledger is never reconstructed."""
    config, paths = _usage_runtime(tmp_path)
    # A database from before the usage ledger: its Agno-layout run row holds the run's messages.
    names = AgnoTableNames("code")
    state_root = tmp_path / "agent_state/agents/code"
    database = names.database_path(state_root)
    database.parent.mkdir(parents=True)
    run = _run()
    assert run.metrics is not None
    with closing(sqlite3.connect(database)) as connection, connection:
        for statement in agno_runs_sql(names):
            connection.execute(statement)
        connection.execute(
            "INSERT INTO code_sessions (session_id, session_type, agent_id, user_id, session_data, created_at) "
            "VALUES ('session', 'agent', 'code', ?, ?, ?)",
            (run.user_id, json.dumps({"session_metrics": run.metrics.to_dict()}), run.created_at),
        )
        connection.execute(
            "INSERT INTO code_sessions_runs (run_id, session_id, run_type, agent_id, user_id, status, run_index, "
            "run_data, created_at) VALUES (?, 'session', 'agent', 'code', ?, ?, 0, ?, ?)",
            (run.run_id, run.user_id, run.status.value, json.dumps(run.to_dict()), run.created_at),
        )
    storage = create_agent_state_storage("code", state_root)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert [row.totals.input_tokens for row in report.request_breakdown] == [120_000, 130_000]
    with sqlite3.connect(storage.path) as connection:
        payload = json.loads(connection.execute("SELECT usage_data FROM code_sessions_usage").fetchone()[0])
        del payload["requests"]
        connection.execute("UPDATE code_sessions_usage SET usage_data = ?", (json.dumps(payload),))
    create_agent_state_storage("code", state_root)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.totals.total_tokens == 250_014
    assert report.request_breakdown == ()
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1
