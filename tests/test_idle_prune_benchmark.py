"""Contract tests for the offline idle-compaction counterfactual."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from mindroom.history.replay import compaction_marker
from mindroom.llm.request_identity import request_prefixes
from scripts.testing import benchmark_idle_pruning as benchmark


@pytest.mark.parametrize("provider", ["anthropic", "ollama"])
def test_only_older_tool_output_crosses_the_idle_threshold(provider: str) -> None:
    """Moving the same mass into the latest run or conversation text removes the benefit."""
    rows = {
        attempt.name: benchmark.measure_attempt(attempt)
        for attempt in benchmark.synthetic_attempts()
        if attempt.fork.sizer.configured_provider == provider
    }
    older, latest, text = (rows[name] for name in ("older_tool", "latest_tool", "conversation_text"))
    assert older.warm_tokens == latest.warm_tokens == text.warm_tokens
    assert older.prune_ids == ("result-older",)
    assert older.cold_pruned_tokens < older.idle_threshold <= older.warm_tokens
    assert older.below_idle_threshold
    assert older.resume_without_idle_tokens < older.warm_tokens
    assert older.resume_after_idle_tokens < older.resume_without_idle_tokens
    for control in (latest, text):
        assert control.eligible_warm_attempt
        assert control.prune_ids == ()
        assert control.cold_pruned_tokens == control.warm_tokens
        assert not control.below_idle_threshold
        assert control.resume_without_idle_tokens > older.resume_without_idle_tokens


def test_guard_cases_and_report_denominator(capsys: pytest.CaptureFixture[str]) -> None:
    """Report only strict crossings and distinguish excluded attempts from no-benefit controls."""
    benchmark.main()
    report = json.loads(capsys.readouterr().out)
    rows = {(row["provider"], row["name"]): row for row in report["attempts"]}
    for provider in ("anthropic", "ollama"):
        equality = rows[provider, "threshold_equality"]
        assert equality["prune_ids"] == ["result-older"]
        assert equality["cold_pruned_tokens"] == equality["idle_threshold"]
        assert not equality["below_idle_threshold"]
        anchor = rows[provider, "lost_usage_anchor"]
        assert anchor["prune_ids"] == ["result-older"]
        assert anchor["cold_local_estimate_tokens"] < anchor["idle_threshold"] <= anchor["cold_pruned_tokens"]
        assert not anchor["below_idle_threshold"]
        prepruned = rows[provider, "already_pruned"]
        assert prepruned["eligible_warm_attempt"]
        assert prepruned["prune_ids"] == []
        assert prepruned["cold_pruned_tokens"] == prepruned["warm_tokens"]
    for name in ("native_route", "strict_prefix"):
        row = rows["anthropic", name]
        assert row["eligible_warm_attempt"]
        assert row["prune_ids"] == []
        assert row["cold_prune_exclusion"] == name
        assert not row["below_idle_threshold"]
    for provider, name in (("anthropic", "paused_run"), ("ollama", "forced_compaction")):
        assert not rows[provider, name]["eligible_warm_attempt"]
        assert rows[provider, name]["prune_ids"] == []
    totals = report["summary"]
    assert totals["eligible_warm_attempts"] == 14
    assert totals["below_idle_threshold"] == 2
    assert totals["fraction_below_idle_threshold"] == 2 / 14
    crossed = [row for row in rows.values() if row["below_idle_threshold"]]
    for kind in ("input", "output"):
        assert (
            totals[f"avoided_summary_{kind}_tokens"] == sum(row[f"idle_summary_{kind}_tokens"] for row in crossed) > 0
        )


def test_measurement_leaves_warm_prefix_and_durable_snapshot_unchanged() -> None:
    """The successful counterfactual rewrites only a disposable cold request."""
    attempt = next(attempt for attempt in benchmark.synthetic_attempts() if attempt.name == "older_tool")
    session, fork = attempt.session, attempt.fork
    saved = deepcopy(session)
    marker = compaction_marker(session)
    assert marker[0] is not None
    prefix = request_prefixes(fork.sizer.model, fork.request)
    messages = deepcopy([message.to_dict() for message in fork.request.messages])

    first = benchmark.measure_attempt(attempt)
    assert first.below_idle_threshold
    assert benchmark.measure_attempt(attempt) == first
    assert [message.to_dict() for message in fork.request.messages] == messages
    assert request_prefixes(fork.sizer.model, fork.request) == prefix
    assert session == saved
    assert compaction_marker(session) == marker
