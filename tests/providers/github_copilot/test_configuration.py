"""Copilot credentials and settings through the normal provider registry and doctor."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from mindroom.cli.doctor import _check_github_copilot, _check_providers
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.llm.errors import AuthenticationFailed, InvalidRequest
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, complete
from mindroom.providers.credentials import missing_model_api_key_provider
from mindroom.providers.github_copilot.adapter import GitHubCopilotProvider
from mindroom.providers.github_copilot.builder import build_provider
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system import dependencies
from tests.providers.bare_adapter import bare_adapter
from tests.providers.github_copilot.fake_copilot import MODEL_ID, TOKEN, auto_metadata
from tests.providers.github_copilot.support import fake_cli

if TYPE_CHECKING:
    from pathlib import Path


def test_explicit_auth_beats_copilot_env_and_the_login(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GH_TOKEN=explicit-test-key\nCOPILOT_GITHUB_TOKEN=env-test-key\n")
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"COPILOT_GITHUB_TOKEN_FILE": "does-not-exist"},
    )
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


@pytest.mark.parametrize("source", ["process", "dotenv"])
@pytest.mark.parametrize("problem", ["missing", "unreadable", "empty", "blank", "blank-direct"])
def test_configured_but_unusable_token_never_falls_back_to_host_login(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    source: str,
    problem: str,
) -> None:
    cli = fake_cli(tmp_path)
    token_file = tmp_path / "private-token-path"
    source_name = "COPILOT_GITHUB_TOKEN_FILE"
    value = token_file.name
    if problem == "unreadable":
        token_file.mkdir()  # Reading a directory fails regardless of the test runner's permissions.
    elif problem in {"empty", "blank"}:
        token_file.write_text("" if problem == "empty" else " \n\t")
    elif problem == "blank-direct":
        source_name, value = "COPILOT_GITHUB_TOKEN", " "
    if source == "dotenv":
        (tmp_path / ".env").write_text(f'{source_name}="{value}"\n')
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=cli.storage,
        process_env={source_name: value} if source == "process" else {},
    )
    model = ModelConfig(provider="copilot", id=MODEL_ID, extra_kwargs={"cli_path": str(cli.root / "copilot")})
    provider = build_provider(model, paths, execution_identity=None, auto_install=False)

    async def check() -> None:
        with pytest.raises(AuthenticationFailed, match=source_name):
            await complete(provider, ModelRequest(messages=[Message(role="user", content="Hello")]))
        with pytest.raises(AuthenticationFailed, match=source_name):
            await provider.preflight()

    asyncio.run(check())
    assert _check_providers(Config(models={"target": model}), paths) == (0, 1, 0)
    output = capsys.readouterr().out
    assert "could not read a non-empty token" in output
    assert source_name in output
    assert token_file.name not in output
    assert not cli.entries()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("cli_path", 123, "cli_path must be a non-blank string"),
        ("cli_path", " ", "cli_path must be a non-blank string"),
        ("api_key", {"invalid": "private-key-detail"}, "api_key must be a string"),
    ],
)
def test_malformed_settings_fail_validation_and_doctor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    value: object,
    message: str,
) -> None:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    # ModelConfig already rejects a non-string key; exercise the adapter's validation for unchecked copies too.
    model = ModelConfig(provider="copilot", id=MODEL_ID).model_copy(update={"extra_kwargs": {name: value}})
    with pytest.raises(ValueError, match=message):
        build_provider(model, paths, execution_identity=None, auto_install=False)

    assert _check_providers(Config(models={"target": model}), paths) == (0, 1, 0)
    output = capsys.readouterr().out
    assert message in output
    assert "private-key-detail" not in output


def test_cli_path_does_not_accept_a_file_indirection(tmp_path: Path) -> None:
    (tmp_path / "cli-path").write_text("/should/not/be/used")
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"COPILOT_CLI_PATH_FILE": "cli-path"},
    )
    model = ModelConfig(provider="copilot", id=MODEL_ID)
    assert build_provider(model, paths, execution_identity=None, auto_install=False).cli_path is None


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


@pytest.mark.parametrize("auto_install", [True, False], ids=["enabled", "disabled"])
def test_doctor_handles_a_missing_copilot_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    auto_install: bool,
) -> None:
    cli = fake_cli(tmp_path)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=cli.storage,
        process_env={} if auto_install else {"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1"},
    )
    model = ModelConfig(provider="github_copilot", id=MODEL_ID, extra_kwargs={"cli_path": str(cli.root / "copilot")})
    config = Config(
        models={"default": model, "other": model, "unset": model.model_copy(update={"api_key": "${UNSET}"})},
    )
    installs: list[list[str]] = []
    monkeypatch.setattr(dependencies, "check_deps_installed", lambda _: bool(installs))
    monkeypatch.setattr(dependencies, "_install_optional_extras", lambda extras: installs.append(extras) or True)

    assert _check_github_copilot(config, paths, config.models.keys()) == ((2, 1, 0) if auto_install else (0, 2, 0))

    output = capsys.readouterr().out
    assert "github_copilot (unset): GitHub Copilot cannot answer (UNSET not set)" in output
    assert installs == ([["github_copilot"]] if auto_install else [])
    if not auto_install:
        assert output.count("Missing dependencies:") == 1
        assert "github_copilot (default): GitHub Copilot cannot answer (Missing dependencies:" in output
        assert "mindroom[github_copilot]" in output
        assert not cli.entries()


def test_doctor_reports_invalid_model_config_after_a_missing_copilot_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    model = ModelConfig(provider="github_copilot", id=MODEL_ID)
    config = Config(
        models={
            "default": model,
            "invalid": model.model_copy(update={"extra_kwargs": {"cli_path": " "}}),
            "other": model,
        },
    )
    installs: list[list[str]] = []
    monkeypatch.setattr(dependencies, "check_deps_installed", lambda _: False)
    monkeypatch.setattr(dependencies, "_install_optional_extras", lambda extras: installs.append(extras) or False)

    assert _check_github_copilot(config, paths, config.models.keys()) == (0, 2, 0)

    output = capsys.readouterr().out
    assert output.count("Missing dependencies:") == 1
    assert "github_copilot (default): GitHub Copilot cannot answer (Missing dependencies:" in output
    assert "github_copilot (invalid): GitHub Copilot cannot answer (cli_path must be a non-blank string)" in output
    assert installs == [["github_copilot"]]


def test_doctor_checks_other_models_after_a_preflight_import_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    config = Config(
        models={
            "broken": ModelConfig(provider="github_copilot", id="broken"),
            "eligible": ModelConfig(provider="github_copilot", id=MODEL_ID),
        },
    )

    async def preflight(provider: GitHubCopilotProvider) -> None:
        if provider.identity.id == "broken":
            msg = "Cannot import a preflight helper"
            raise ImportError(msg)

    monkeypatch.setattr(GitHubCopilotProvider, "preflight", preflight)

    assert _check_github_copilot(config, paths, config.models.keys()) == (1, 1, 0)
    output = capsys.readouterr().out
    assert "github_copilot (broken): GitHub Copilot cannot answer (Cannot import a preflight helper)" in output
    assert "github_copilot (eligible): sign-in and model access verified" in output


def test_auto_with_reasoning_effort_fails_preflight_stream_and_doctor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path, models=[], auto=auto_metadata(enabled=True))
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=cli.storage, process_env={})
    model = ModelConfig(
        provider="github_copilot",
        id="auto",
        extra_kwargs={"cli_path": str(cli.root / "copilot"), "reasoning_effort": "high"},
    )
    provider = build_provider(model, paths, execution_identity=None, auto_install=False)

    async def check() -> None:
        async with asyncio.timeout(10):
            with pytest.raises(InvalidRequest, match="does not support reasoning effort"):
                await provider.preflight()
            with pytest.raises(InvalidRequest, match="does not support reasoning effort"):
                await complete(provider, ModelRequest(messages=[Message(role="user", content="Hello")]))

    asyncio.run(check())
    assert _check_providers(Config(models={"target": model}), paths) == (0, 1, 0)
    message = "GitHub Copilot model 'auto' does not support reasoning effort."
    assert f"GitHub Copilot cannot answer ({message})" in capsys.readouterr().out
    assert not cli.rpc("session.create")
    assert not cli.rpc("session.send")


@pytest.mark.asyncio
async def test_auto_streams_when_the_reasoning_setting_is_omitted(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {"text": ["Hello!"]}, models=[], auto=auto_metadata(enabled=True))
    provider = cli.provider(model="auto", reasoning_effort="high")
    request = ModelRequest(
        messages=[Message(role="user", content="Hello")],
        overrides=RequestOverrides(omit_thinking_setting=True),
    )

    async with asyncio.timeout(10):
        turn = await complete(provider, request)

    assert turn.message.content == "Hello!"
    [created] = cli.rpc("session.create")
    assert "reasoningEffort" not in created["inference"]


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
