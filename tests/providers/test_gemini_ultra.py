"""Offline checks for the disabled Google AI Ultra route and its paid-route boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mindroom.cli import google_ai_ultra
from mindroom.cli.doctor import _check_providers
from mindroom.cli.main import app
from mindroom.config.judgment_resolution import cold_cache
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.policy import GOOGLE_AI_ULTRA_OAUTH_SERVICE, credential_service_policy
from mindroom.providers import credentials, key_checks
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import check_extra_kwargs, configured_model, supports_tool_free_requests
from mindroom.usage.provider_accounts import discover_accounts

if TYPE_CHECKING:
    from pathlib import Path

_ULTRA = {"provider": "gemini", "id": "gemini-4-neon", "extra_kwargs": {"auth_mode": "google_ai_ultra"}}
_PAID = {"provider": "google", "id": "gemini-4-neon"}


def test_disabled_selector_rejects_config_before_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production selector cannot produce even a configured model for this route."""
    lookup = Mock(side_effect=AssertionError("Unexpected credential access"))
    monkeypatch.setattr(credentials, "dashboard_api_key", lookup)
    with pytest.raises(ValidationError, match="disabled pending partner approval"):
        Config.model_validate({"models": {"default": _ULTRA}})
    lookup.assert_not_called()
    assert not ModelConfig.model_validate(_PAID).uses_google_ai_ultra


@pytest.mark.usefixtures("_synthetic_partner")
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
@pytest.mark.usefixtures("_synthetic_partner")
def test_rejects_incompatible_knobs(override: dict[str, Any]) -> None:
    """Unsupported configuration is rejected, not silently applied to another route."""
    with pytest.raises(ValidationError, match="Google AI Ultra"):
        ModelConfig.model_validate(_ULTRA | override)


@pytest.mark.parametrize("from_ultra", [False, True])
@pytest.mark.usefixtures("_synthetic_partner")
def test_no_model_fallback_either_way(*, from_ultra: bool) -> None:
    """Neither route may enter the other as a fallback."""
    primary, fallback = (_ULTRA, _PAID) if from_ultra else (_PAID, _ULTRA)
    with pytest.raises(ValidationError, match="Google AI Ultra"):
        Config.model_validate({"models": {"default": primary | {"fallbacks": ["other"]}, "other": fallback}})


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "inherited"])
@pytest.mark.parametrize(
    ("source", "target"),
    [
        pytest.param(_ULTRA, _PAID, id="ultra-to-paid"),
        pytest.param(_PAID, _ULTRA, id="paid-to-ultra"),
        pytest.param(_ULTRA, _ULTRA, id="ultra-to-ultra"),
    ],
)
@pytest.mark.usefixtures("_synthetic_partner")
def test_no_cold_cache_switch_with_ultra(source: dict[str, Any], target: dict[str, Any], *, explicit: bool) -> None:
    """Explicit switches are rejected and inherited switches skip Ultra without judging."""
    agent: dict[str, Any] = {"display_name": "Assistant"}
    data = {"models": {"default": source, "cheap": target}, "agents": {"assistant": agent}}
    settings = {"cheap_model": "cheap", "cold_cache": {}}
    if explicit:
        agent.update(settings)
        with pytest.raises(ValidationError, match="Google AI Ultra"):
            Config.model_validate(data)
    else:
        assert cold_cache(Config.model_validate(data | {"defaults": settings}), "assistant") is None


@pytest.mark.parametrize("command", ["login", "status", "logout"])
def test_disabled_cli(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The group is hidden and every subcommand reports that the build is disabled."""
    activate = Mock(side_effect=AssertionError("Unexpected runtime setup"))
    monkeypatch.setattr(google_ai_ultra, "activate_cli_runtime", activate)
    runner = CliRunner()
    assert "google-ai-ultra" not in runner.invoke(app, ["--help"]).output
    result = runner.invoke(app, ["google-ai-ultra", command])
    assert result.exit_code == 1
    assert "partner approval" in result.output
    activate.assert_not_called()


@pytest.mark.usefixtures("_synthetic_partner")
def test_subscription_alias_neither_inherits_price_nor_can_be_budget_fallback() -> None:
    """A paid alias with the same model ID cannot make the subscriber route priced."""
    from mindroom.budgets.pricing import is_priced_model  # noqa: PLC0415

    models = {"default": _ULTRA, "paid": _PAID | {"pricing": {"input": 1, "output": 2}}}
    config = Config.model_validate({"models": models, "budgets": {"fallback_model": "paid", "monthly_limit_usd": 0}})
    assert is_priced_model(config, "paid")
    assert not is_priced_model(config, "default")
    with pytest.raises(ValidationError, match="Google AI Ultra cannot be a budget fallback"):
        Config.model_validate({"models": models, "budgets": {"fallback_model": "default"}})


@pytest.mark.usefixtures("_synthetic_partner")
def test_subscription_and_paid_credential_discovery_stay_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct discovery, doctor, and upload checks cannot treat the subscriber as a paid alias."""
    config = Config.model_validate({"models": {"default": _ULTRA}})
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    model = config.models["default"]
    check_extra_kwargs(model, paths)
    assert not supports_tool_free_requests(model, paths)
    assert not key_checks.model_uses_probe_endpoint(model, runtime_paths=paths)
    assert not key_checks.model_uses_probe_origin(model, "google", runtime_paths=paths)
    assert key_checks.authored_gemini_upload_endpoint(model) is None
    assert not credential_service_policy(GOOGLE_AI_ULTRA_OAUTH_SERVICE, "user").grantable
    assert not credential_service_policy(GOOGLE_AI_ULTRA_OAUTH_SERVICE, "user").leasable
    lookup = Mock(side_effect=AssertionError("Unexpected paid credential lookup"))
    monkeypatch.setattr("mindroom.cli.doctor.provider_key_with_source", lookup)
    assert _check_providers(config, paths) == (0, 0, 0)
    lookup.assert_not_called()
    dashboard_lookup = Mock(return_value="dashboard-key")
    monkeypatch.setattr(credentials, "dashboard_api_key", dashboard_lookup)
    assert configured_model(config, paths, "default").api_key is None
    dashboard_lookup.assert_not_called()
    config.models["paid"] = ModelConfig.model_validate(_PAID | {"api_key": "configured-key"})
    assert configured_model(config, paths, "paid").api_key == "dashboard-key"
    dashboard_lookup.assert_called_once_with("paid", paths)
    [account] = discover_accounts(config, paths)
    assert account.model_keys == ("paid",)
    assert account.usage_keys == {("Google", "gemini-4-neon")}
