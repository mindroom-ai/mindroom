"""Offline checks for the disabled Google AI Ultra route and its paid-route boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mindroom.cli.main import app
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.errors import AuthenticationFailed
from mindroom.providers import credentials, key_checks
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider

if TYPE_CHECKING:
    from pathlib import Path

_ULTRA = {"provider": "gemini", "id": "gemini-4-neon", "extra_kwargs": {"auth_mode": "google_ai_ultra"}}
_PAID = {"provider": "google", "id": "gemini-4-neon"}


def test_disabled_never_looks_up_paid_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A disabled alias fails without even opening the dashboard credential store."""
    config = Config(models={"default": ModelConfig.model_validate(_ULTRA)})
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    lookup = Mock(side_effect=AssertionError("Unexpected credential access"))
    monkeypatch.setattr(credentials, "dashboard_api_key", lookup)
    with pytest.raises(AuthenticationFailed, match="partner approval"):
        build_model_provider(config, paths)
    lookup.assert_not_called()
    assert not key_checks.model_uses_probe_endpoint(config.models["default"], runtime_paths=paths)
    assert not key_checks.model_uses_probe_origin(config.models["default"], "google", runtime_paths=paths)


def test_ultra_has_disjoint_identity() -> None:
    """Identically named paid and subscriber models never share their usage identity."""
    assert model_identity(ModelConfig.model_validate(_ULTRA)).provider == "google_ai_ultra"
    assert model_identity(ModelConfig.model_validate(_PAID)).provider == "Google"


@pytest.mark.parametrize(
    "override",
    [
        {"id": "gemini-image"},
        {"provider": "openai"},
        {"api_key": "invented-key"},
        {"host": "https://example.invalid"},
        {"pricing": {"input": 1, "output": 2}},
        *(
            {"extra_kwargs": {"auth_mode": "google_ai_ultra", key: value}}
            for key, value in (
                ("vertexai", True),
                ("search", True),
                ("client_params", {"http_options": {"headers": {"X-Fake": "invented"}}}),
                ("generation_config", {}),
                ("cache_system_prompt", True),
            )
        ),
    ],
)
def test_rejects_incompatible_knobs(override: dict[str, Any]) -> None:
    """Unsupported configuration is rejected, not silently applied to another route."""
    with pytest.raises(ValidationError, match="Google AI Ultra"):
        ModelConfig.model_validate(_ULTRA | override)


@pytest.mark.parametrize("from_ultra", [False, True])
def test_no_model_fallback_either_way(*, from_ultra: bool) -> None:
    """Neither route may enter the other as a fallback."""
    primary, fallback = (_ULTRA, _PAID) if from_ultra else (_PAID, _ULTRA)
    with pytest.raises(ValidationError, match="Google AI Ultra"):
        Config.model_validate({"models": {"default": primary | {"fallbacks": ["other"]}, "other": fallback}})


@pytest.mark.parametrize("command", ["login", "status", "logout"])
def test_disabled_cli(command: str) -> None:
    """The group is hidden and every subcommand reports that the build is disabled."""
    runner = CliRunner()
    assert "google-ai-ultra" not in runner.invoke(app, ["--help"]).output
    result = runner.invoke(app, ["google-ai-ultra", command])
    assert result.exit_code == 1
    assert "partner approval" in result.output


def test_subscription_alias_neither_inherits_price_nor_can_be_budget_fallback() -> None:
    """A paid alias with the same model ID cannot make the subscriber route priced."""
    from mindroom.budgets.pricing import is_priced_model  # noqa: PLC0415

    models = {"default": _ULTRA, "paid": _PAID | {"pricing": {"input": 1, "output": 2}}}
    config = Config.model_validate({"models": models, "budgets": {"fallback_model": "paid", "monthly_limit_usd": 0}})
    assert is_priced_model(config, "paid")
    assert not is_priced_model(config, "default")
    with pytest.raises(ValidationError, match="Google AI Ultra cannot be a budget fallback"):
        Config.model_validate({"models": models, "budgets": {"fallback_model": "default"}})
