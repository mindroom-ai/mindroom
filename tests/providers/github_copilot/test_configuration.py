"""Copilot credentials and settings through the normal provider registry and doctor."""
# ruff: noqa: D103

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.cli.doctor import _check_providers
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.providers.credentials import missing_model_api_key_provider
from mindroom.providers.github_copilot.adapter import GitHubCopilotProvider
from mindroom.providers.registry import build_model_provider
from tests.providers.bare_adapter import bare_adapter
from tests.providers.github_copilot.fake_copilot import MODEL_ID, TOKEN
from tests.providers.github_copilot.support import fake_cli

if TYPE_CHECKING:
    from pathlib import Path


def test_explicit_auth_beats_copilot_env_and_the_login(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GH_TOKEN=explicit-test-key\nCOPILOT_GITHUB_TOKEN=env-test-key\n")
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    config = Config(
        models={
            "target": ModelConfig(provider="copilot", id=MODEL_ID, extra_kwargs={"api_key": "${GH_TOKEN}"}),
            "other": ModelConfig(provider="github_copilot", id=MODEL_ID),
        },
    )

    def adapter(model: str) -> GitHubCopilotProvider:
        provider = bare_adapter(build_model_provider(config, paths, model))
        assert isinstance(provider, GitHubCopilotProvider)
        assert "api_key" not in provider.model_params
        return provider

    assert adapter("target").settings.api_key == "explicit-test-key"
    assert adapter("other").settings.api_key == "env-test-key"
    credentials = get_runtime_shared_credentials_manager(paths)
    credentials.save_credentials("model:target", {"api_key": TOKEN})
    assert adapter("target").settings.api_key == TOKEN


def test_token_file_cli_path_and_reasoning_level_are_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = fake_cli(tmp_path)
    monkeypatch.setenv("PATH", str(cli.root))
    (tmp_path / "token").write_text(TOKEN)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"COPILOT_GITHUB_TOKEN_FILE": str(tmp_path / "token"), "COPILOT_CLI_PATH": "/not/used"},
    )
    model = ModelConfig(
        provider="github_copilot",
        id=MODEL_ID,
        extra_kwargs={"cli_path": "copilot", "reasoning_effort": "low"},
        reasoning={"levels": ["off", "high"], "default": "high"},
    )
    provider = bare_adapter(build_model_provider(Config(models={"target": model}), paths, "target@off"))

    assert isinstance(provider, GitHubCopilotProvider)
    assert provider.cli_path == str(cli.root / "copilot")
    assert provider.settings.api_key == TOKEN
    assert provider.model_params["reasoning_effort"] == "none"
    assert provider.capabilities.prompt_cache is None


@pytest.mark.asyncio
async def test_missing_explicit_reference_fails_before_the_runtime_gets_a_request(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    model = ModelConfig(
        provider="github_copilot",
        id=MODEL_ID,
        api_key="${TEST_COPILOT_MODEL_KEY}",
        extra_kwargs={"cli_path": str(cli.root / "copilot")},
    )
    provider = build_model_provider(Config(models={"default": model}), paths)
    with pytest.raises(AuthenticationFailed, match="TEST_COPILOT_MODEL_KEY not set"):
        await complete(provider, ModelRequest(messages=[Message(role="user", content="Hello")]))

    assert not cli.entries()


def test_doctor_checks_model_access_with_the_dashboard_credential_and_without_prompts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=cli.storage,
        process_env={"COPILOT_CLI_PATH": str(cli.root / "copilot"), "GITHUB_TOKEN": "must-not-use"},
    )
    config = Config(
        models={
            "eligible": ModelConfig(provider="github_copilot", id=MODEL_ID, api_key="${NOT_SET}"),
            "unavailable": ModelConfig(provider="copilot", id="not-in-the-catalog"),
        },
    )
    credentials = get_runtime_shared_credentials_manager(paths)
    credentials.save_credentials("model:eligible", {"api_key": TOKEN})

    assert missing_model_api_key_provider(config, paths, "unavailable") is None
    assert _check_providers(config, paths) == (1, 1, 0)

    output = capsys.readouterr().out
    assert "sign-in and model access verified" in output
    assert "not-in-the-catalog" in output
    assert TOKEN not in output
    assert [entry["sdk_token_matches"] for entry in cli.entries("spawn")] == [True, False]
    assert not cli.rpc("session.create")
    assert not cli.rpc("session.send")


def test_unreadable_credentials_do_not_abort_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unreadable(*_args: object) -> None:
        msg = "Cannot read credential store"
        raise PermissionError(msg)

    monkeypatch.setattr("mindroom.providers.credentials.get_runtime_shared_credentials_manager", unreadable)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    config = Config(models={"target": ModelConfig(provider="copilot", id=MODEL_ID)})

    assert _check_providers(config, paths) == (0, 0, 1)
    assert "Cannot read credential store" in capsys.readouterr().out
