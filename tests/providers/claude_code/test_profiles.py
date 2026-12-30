"""Operator-selected Claude Code profiles through the real SDK and the fake CLI."""
# ruff: noqa: D103

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.models import CompactionConfig, ModelPricing
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.summarizer import load_summarizer, summarize_runs
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.provider import ModelRequest, ProviderCallSink, complete
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.provider_accounts import discover_accounts
from mindroom.usage.provider_analytics import attribute_7d_usage
from mindroom.usage.provider_limits import get_provider_usage_snapshot
from mindroom.usage.provider_usage_scan import scan_provider_usage
from mindroom.usage.stats import UsageDailyBreakdownRow, UsageModelBreakdownRow
from tests.fakes.summary_model import formatted_summary
from tests.providers.claude_code.support import CONVERSATION, fake_cli, text_turn, user
from tests.support.sessions import persist_runs

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.usage import ProviderCall


@pytest.mark.asyncio
async def test_same_model_switches_profile_instead_of_continuing_its_parked_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ambient = tmp_path / "ambient"
    other = tmp_path / "other"
    other.mkdir()
    # Keep the spelling supplied to the unmodified CLI, even when it names a symlink.
    profile = tmp_path / "other-link"
    profile.symlink_to(other, target_is_directory=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(ambient))
    cli = fake_cli(
        tmp_path,
        profiles={
            str(ambient): {"turns": [text_turn("Ambient."), text_turn("Still ambient.")]},
            str(profile): {"turns": [text_turn("Other profile.")]},
        },
    )
    first = cli.provider(execution_identity=CONVERSATION)
    opening = user("Hello.")
    answer = await complete(first, ModelRequest(messages=[opening]))
    assert answer.content == "Ambient."

    second = cli.provider(execution_identity=CONVERSATION, config_dir=str(profile))
    follow_up = ModelRequest(messages=[opening, answer.message, user("And now?")])
    assert (await complete(second, follow_up)).content == "Other profile."
    assert (await complete(first, follow_up)).content == "Still ambient."
    assert [entry["config_dir"] for entry in cli.events("spawn")] == [str(ambient), str(profile)]
    assert os.environ["CLAUDE_CONFIG_DIR"] == str(ambient)
    assert "config_dir" not in second.model_params


@pytest.mark.parametrize("fallbacks", [[], ["backup"]], ids=["refuse", "authored-fallback"])
@pytest.mark.asyncio
async def test_a_parked_process_cannot_continue_after_its_profile_is_removed(
    tmp_path: Path,
    fallbacks: list[str],
) -> None:
    primary, backup = tmp_path / "primary", tmp_path / "backup"
    primary.mkdir()
    backup.mkdir()
    cli = fake_cli(
        tmp_path,
        profiles={
            str(primary): {"turns": [text_turn("Primary."), text_turn("Stale primary.")]},
            str(backup): {"turns": [text_turn("Backup.")]},
        },
    )
    config = Config(
        models={
            "default": cli.model(config_dir=str(primary)).model_copy(update={"fallbacks": fallbacks}),
            "backup": cli.model(config_dir=str(backup)),
        },
    )
    provider = build_model_provider(config, cli.runtime_paths, execution_identity=CONVERSATION)
    opening = user("Hello.")
    answer = await complete(provider, ModelRequest(messages=[opening]))
    assert answer.content == "Primary."
    primary.rename(tmp_path / "removed")

    follow_up = ModelRequest(messages=[opening, answer.message, user("And now?")])
    if fallbacks:
        result = await complete(provider, follow_up)
        assert result.content == "Backup."
        assert result.message.meta.fallback_model == "backup"
    else:
        with pytest.raises(AuthenticationFailed, match="profile directory is missing or unavailable") as caught:
            await complete(provider, follow_up)
        assert str(primary) not in str(caught.value)
    assert [row["config_dir"] for row in cli.events("spawn")] == [str(primary), *([str(backup)] if fallbacks else [])]
    assert len(cli.events("user")) == (2 if fallbacks else 1)
    assert not primary.exists()


@pytest.mark.parametrize("failure", ["missing", "signed out", "expired"])
@pytest.mark.asyncio
async def test_unavailable_profile_only_uses_a_backup_if_authored(tmp_path: Path, failure: str) -> None:
    primary, backup = tmp_path / "primary", tmp_path / "backup"
    backup.mkdir()
    if failure != "missing":
        primary.mkdir()
    expired = [{"text": "Please run /login", "error": "authentication_failed"}, {"result": {"is_error": True}}]
    cli = fake_cli(
        tmp_path,
        {"turns": [text_turn("The unconfigured default must not answer.")]},
        profiles={
            str(primary): {"account": {"tokenSource": "none"}} if failure == "signed out" else {"turns": [expired]},
            str(backup): {"turns": [text_turn("Backup account.")]},
        },
    )
    models = {"default": cli.model(config_dir=str(primary)), "backup": cli.model(config_dir=str(backup))}
    config = Config(models=models)
    request = ModelRequest(messages=[user("Hello.")])
    with pytest.raises(AuthenticationFailed, match="claude auth login") as caught:
        await complete(build_model_provider(config, cli.runtime_paths), request)
    assert str(primary) not in str(caught.value)
    assert [row["config_dir"] for row in cli.events("spawn")] == ([] if failure == "missing" else [str(primary)])
    assert primary.is_dir() == (failure != "missing")

    models["default"] = models["default"].model_copy(update={"fallbacks": ["backup"]})
    turn = await complete(build_model_provider(Config(models=models), cli.runtime_paths), request)
    assert turn.content == "Backup account."
    assert turn.message.meta.fallback_model == "backup"
    assert cli.events("spawn")[-1]["config_dir"] == str(backup)
    assert len(cli.events("user")) == (3 if failure == "expired" else 1)


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.asyncio
async def test_compaction_only_switches_profiles_with_an_authored_fallback(
    tmp_path: Path,
    *,
    authored: bool,
    reloaded: bool,
) -> None:
    primary, backup = tmp_path / "summary", tmp_path / "reply"
    primary.mkdir()
    backup.mkdir()
    cli = fake_cli(
        tmp_path,
        profiles={
            str(primary): {"account": {"tokenSource": "none"}},
            str(backup): {"turns": [text_turn(formatted_summary("Backup summary."))]},
        },
    )
    summary = cli.model(config_dir=str(primary)).model_copy(
        update={
            "context_window": 48_000,
            "fallbacks": ["reply"] if authored else [],
        },
    )
    reply = cli.model(config_dir=str(backup)).model_copy(update={"context_window": 48_000})
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent")},
        models={"default": reply, "summary": summary, "reply": reply},
    )
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    retained = config.model_copy(deep=True)
    if reloaded:
        config.models["reply"] = summary.model_copy(update={"fallbacks": []})
    settings = config.resolve_scope("agent").history_settings
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=settings,
        active_model_name="reply",
        active_config=retained,
    ).execution_plan
    assert not plan.can_summarize_on_active_connection
    assert [candidate.model_name for candidate in plan.compaction_fallbacks] == (["reply"] if authored else [])
    if reloaded:
        # An explicitly authored candidate uses the live alias if it no longer matches the retained provider.
        assert all(not candidate.use_bound_active_route for candidate in plan.compaction_fallbacks)
        return
    summarizer = load_summarizer(
        plan,
        settings,
        config=config,
        runtime_paths=cli.runtime_paths,
        session_id="session",
        scope=HistoryScope(kind="agent", scope_id="agent"),
        on_usage=None,
    )
    runs = [RunRecord(run_id="run", status=RunStatus.completed, messages=[user("Summarize this.")])]
    if authored:
        assert await summarize_runs(summarizer, None, runs) == (formatted_summary("Backup summary."), "reply")
    else:
        with pytest.raises(AuthenticationFailed, match="not signed in"):
            await summarize_runs(summarizer, None, runs)
    assert [row["config_dir"] for row in cli.events("spawn")] == (
        [str(primary), str(backup)] if authored else [str(primary)]
    )


@pytest.mark.parametrize("explicit", [False, True], ids=["ambient", "explicit-then-ambient"])
@pytest.mark.asyncio
async def test_retained_usage_does_not_credit_a_removed_claude_profile(
    tmp_path: Path,
    *,
    explicit: bool,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    cli = fake_cli(tmp_path, {"turns": [text_turn("Hello.")]})
    default = cli.model().model_copy(update={"pricing": ModelPricing(input=100, output=100)})
    model = default.model_copy(update={"extra_kwargs": {**(default.extra_kwargs or {}), "config_dir": str(profile)}})
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent")},
        models={"default": model if explicit else default},
    )
    paths = cli.runtime_paths
    calls: list[ProviderCall] = []
    request = ModelRequest(messages=[user("Hi")], provider_call_sink=ProviderCallSink(record=calls.append))
    await complete(build_model_provider(config, paths), request)
    (call,) = calls
    assert call.tokens is not None
    assert call.to_dict().get("claude_explicit_profile") is (True if explicit else None)
    assert str(profile) not in str(call.to_dict())
    now = datetime.now(UTC)
    config.models["default"] = default
    persist_runs(
        create_session_storage("agent", config, paths, None),
        ConversationSession(kind="agent", session_id="retained", owner_id="agent"),
        RunRecord(
            run_id="run",
            status=RunStatus.completed,
            created_at=int(now.timestamp()),
            model=call.model_id,
            model_provider=call.provider,
            metrics=RunMetrics(tokens=call.tokens),
            provider_calls=calls,
        ),
    )
    report = await scan_provider_usage(config=config, runtime_paths=paths, since=0)
    attribution = attribute_7d_usage(discover_accounts(config, paths), report, config, now)
    (daily,) = attribution.daily_7d
    (rollup,) = attribution.top_models_7d
    total = call.tokens.total_tokens
    if explicit:
        assert attribution.tokens_by_account == daily.by_account == {"claude_code:provider": total}
        assert daily.cost_by_account == {"claude_code:provider": 0.0008}
        assert attribution.cost_by_account == {"claude_code:default": None, "claude_code:provider": 0.0008}
        assert attribution.unattributed_tokens_7d == daily.unattributed_tokens == 0
        assert rollup.account_id is None
    else:
        assert attribution.tokens_by_account == daily.by_account == {"claude_code:default": total}
        assert attribution.cost_by_account == daily.cost_by_account == {"claude_code:default": 0.0008}
        assert attribution.mix_by_account["claude_code:default"].input_tokens == 3
        assert attribution.unattributed_tokens_7d == 0
        assert rollup.account_id == "claude_code:default"


@pytest.mark.asyncio
async def test_repointing_an_alias_does_not_inherit_its_old_profiles_cooldown(tmp_path: Path) -> None:
    limited, fresh = tmp_path / "limited", tmp_path / "fresh"
    limited.mkdir()
    fresh.mkdir()
    reset = int((datetime.now(UTC) + timedelta(hours=1)).timestamp())
    limited_turn = [
        {"rate_limit": {"status": "rejected", "rateLimitType": "five_hour", "resetsAt": reset}},
        {"text": "Limit reached", "error": "rate_limit"},
        {"result": {"is_error": True, "api_error_status": 429}},
    ]
    cli = fake_cli(
        tmp_path,
        {"turns": [text_turn("Fallback.")]},
        profiles={str(limited): {"turns": [limited_turn]}, str(fresh): {"turns": [text_turn("Fresh primary.")]}},
    )

    async def reply(profile: Path) -> str | None:
        primary = cli.model(config_dir=str(profile)).model_copy(update={"fallbacks": ["backup"]})
        config = Config(models={"default": primary, "backup": cli.model()})
        result = await complete(build_model_provider(config, cli.runtime_paths), ModelRequest(messages=[user("Hi")]))
        return result.content

    assert await reply(limited) == "Fallback."
    assert await reply(limited) == "Fallback."
    assert await reply(fresh) == "Fresh primary."
    assert [entry["config_dir"] for entry in cli.events("spawn")].count(str(limited)) == 1


@pytest.mark.parametrize("invalid", [None, 42, "", "  ", "relative-private-dir", "~/private-dir", "/private\0dir"])
def test_config_rejects_invalid_profile_paths_without_echoing_them(tmp_path: Path, invalid: object) -> None:
    cli = fake_cli(tmp_path)
    data = {"models": {"default": cli.model(config_dir=invalid).model_dump()}}
    with pytest.raises(
        ConfigRuntimeValidationError,
        match=r"models\.default: extra_kwargs\.config_dir.*absolute",
    ) as caught:
        validate_config_with_runtime(data, cli.runtime_paths)
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
async def test_usage_windows_are_per_profile_and_ambiguous_totals_are_provider_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cli = fake_cli(
        tmp_path,
        profiles={
            str(first): {"usage_probe": {"five_hour": {"used_percent": 15}}},
            str(second): {
                "turns": [
                    [
                        {"rate_limit": {"status": "allowed", "rateLimitType": "five_hour", "utilization": 0.62}},
                        *text_turn("Second account."),
                    ],
                ],
            },
        },
    )
    alpha, beta = cli.model(config_dir=str(first)), cli.model(config_dir=str(second))
    config = Config(models={"alpha": alpha, "alpha-copy": alpha, "beta": beta})
    assert str(first) not in str(config.redacted_authored_model_dump())
    assert (
        await complete(cli.provider(config_dir=str(second)), ModelRequest(messages=[user("Hi")]))
    ).content == "Second account."

    now, identity = datetime.now(UTC), model_identity(alpha)
    totals = TokenCounts(input_tokens=10, output_tokens=5, total_tokens=15)
    model = UsageModelBreakdownRow(identity.provider, identity.id, totals, 1, cost_usd=0.05)
    row = UsageDailyBreakdownRow(now.date().isoformat(), totals, 1, (model,))

    async def scan(
        **_kwargs: object,
    ) -> tuple[tuple[UsageDailyBreakdownRow, ...], dict[str, tuple[UsageDailyBreakdownRow, ...]]]:
        return (row,), {}

    monkeypatch.setattr("mindroom.usage.provider_limits.scan_provider_usage", scan)
    snapshot = await get_provider_usage_snapshot(config=config, runtime_paths=cli.runtime_paths, now=now)
    a, b, group = snapshot.accounts
    assert (a.model_keys, a.windows[0].used_percent, a.stale) == (("alpha", "alpha-copy"), 15.0, False)
    assert (b.model_keys, b.windows[0].used_percent, b.stale) == (("beta",), 62.0, True)
    assert len(cli.events("spawn")) == 3
    assert all(account.tokens_7d == 0 and account.cost_usd_7d is None for account in (a, b))
    assert (group.id, group.provider, group.display_name) == (
        "claude_code:provider",
        "Anthropic (Claude Code)",
        "Anthropic (Claude Code)",
    )
    assert (group.tokens_7d, group.cost_usd_7d, group.model_keys, group.windows) == (15, 0.05, (), ())
    assert (snapshot.unattributed_tokens_7d, snapshot.unattributed_cost_usd_7d) == (0, None)
    assert all(str(path) not in str(snapshot.to_dict()) for path in (first, second))

    # Losing a probe after alias order changes does not move or drop the old reading.
    cli = fake_cli(
        tmp_path,
        profiles={str(first): {}, str(second): {"usage_probe": {"five_hour": {"used_percent": 70}}}},
    )
    renamed = Config(models={"beta": beta, "zulu": alpha})
    refresh = await get_provider_usage_snapshot(config=renamed, runtime_paths=cli.runtime_paths, now=now)
    assert [(acct.model_keys, acct.windows[0].used_percent) for acct in refresh.accounts if acct.windows] == [
        (("beta",), 70.0),
        (("zulu",), 15.0),
    ]
