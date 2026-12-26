"""Operator-selected Claude Code profiles through the real SDK and the fake CLI."""
# ruff: noqa: D103

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.provider import ModelRequest, complete
from mindroom.llm.usage import TokenCounts
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider
from mindroom.usage.provider_limits import get_provider_usage_snapshot
from mindroom.usage.stats import UsageDailyBreakdownRow, UsageModelBreakdownRow
from tests.providers.claude_code.support import CONVERSATION, fake_cli, text_turn, user

if TYPE_CHECKING:
    from pathlib import Path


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
async def test_usage_windows_are_per_profile_and_shared_model_totals_are_unattributed(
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
    a, b = snapshot.accounts
    assert (a.model_keys, a.windows[0].used_percent, a.stale) == (("alpha", "alpha-copy"), 15.0, False)
    assert (b.model_keys, b.windows[0].used_percent, b.stale) == (("beta",), 62.0, True)
    assert len(cli.events("spawn")) == 3
    assert all(account.tokens_7d == 0 and account.cost_usd_7d is None for account in snapshot.accounts)
    assert (snapshot.unattributed_tokens_7d, snapshot.unattributed_cost_usd_7d) == (15, 0.05)
    assert all(str(path) not in str(snapshot.to_dict()) for path in (first, second))

    # Losing a probe after alias order changes does not move or drop the old reading.
    cli = fake_cli(
        tmp_path,
        profiles={str(first): {}, str(second): {"usage_probe": {"five_hour": {"used_percent": 70}}}},
    )
    renamed = Config(models={"beta": beta, "zulu": alpha})
    refresh = await get_provider_usage_snapshot(config=renamed, runtime_paths=cli.runtime_paths, now=now)
    assert [(acct.model_keys, acct.windows[0].used_percent) for acct in refresh.accounts] == [
        (("beta",), 70.0),
        (("zulu",), 15.0),
    ]
