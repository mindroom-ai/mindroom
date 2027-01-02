"""``mindroom doctor`` on the ``claude_code`` route, against a scripted Claude Code process."""
# ruff: noqa: D103

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mindroom.cli.doctor import _check_providers
from mindroom.config.main import Config
from mindroom.tool_system import dependencies
from tests.providers.claude_code.fake_claude import option_value
from tests.providers.claude_code.support import fake_cli, left_behind, text_turn

if TYPE_CHECKING:
    from pathlib import Path

    from tests.providers.claude_code.support import FakeCli


def _check(cli: FakeCli, *names: str, **settings: Any) -> tuple[int, int, int]:  # noqa: ANN401
    model: dict[str, Any] = {
        "provider": "claude_code",
        "id": "claude-invented-1",
        "extra_kwargs": {"cli_path": str(cli.path)},
    }
    models = dict.fromkeys(names or ("default",), model)
    if settings:
        models["wrong"] = {**model, "extra_kwargs": settings}
    config = Config.model_validate({"models": models})
    return _check_providers(config, cli.runtime_paths)


def test_doctor_passes_a_signed_in_claude_code_without_sending_it_a_prompt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path, {"turns": [text_turn("never")]})

    assert _check(cli, "default", "fast") == (1, 0, 0)

    assert "claude_code: Claude Code is signed in to a Claude subscription" in capsys.readouterr().out
    # Both models run one executable, which is started once, asked nothing, and closed.
    assert len(cli.events("spawn")) == len(cli.events("exit")) == 1
    assert cli.events("user") == []
    assert left_behind(cli) == []


def test_doctor_uses_reasoning_instead_of_authored_effort(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, {})
    model = {
        "provider": "claude_code",
        "id": "claude-invented-1",
        "reasoning": {"levels": ["low", "high"], "default": "low"},
        "extra_kwargs": {"cli_path": str(cli.path), "effort": "high"},
    }
    config = Config.model_validate({"models": {"default": model}})

    assert _check_providers(config, cli.runtime_paths) == (1, 0, 0)

    [spawn] = cli.events("spawn")
    args = spawn["args"]
    assert option_value(args, "--effort") == "low"
    assert not cli.events("user")


def test_doctor_fails_a_claude_code_that_is_not_signed_in(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli = fake_cli(tmp_path, {"account": {"tokenSource": "none", "apiProvider": "firstParty"}})

    assert _check(cli) == (0, 1, 0)

    assert "claude auth login" in capsys.readouterr().out.replace("\n", " ")


def test_doctor_can_check_a_subscription_with_an_inherited_anthropic_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.invented.example")
    cli = fake_cli(tmp_path, {})

    assert _check(cli) == (1, 0, 0)

    [spawn] = cli.events("spawn")
    assert "ANTHROPIC_BASE_URL" not in spawn["env_names"]
    assert not cli.events("user")


def test_doctor_only_warns_when_claude_code_could_not_be_started(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path, {})
    cli.path.write_text("#!/bin/sh\nexit 3\n")

    assert _check(cli) == (0, 0, 1)

    assert "could not check Claude Code" in capsys.readouterr().out


def test_doctor_only_warns_when_claude_code_rejects_a_question_about_its_state(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path, {"status_error": "No such request"})

    assert _check(cli) == (0, 0, 1)

    assert "could not check Claude Code" in capsys.readouterr().out
    assert len(cli.events("exit")) == 1


def test_doctor_fails_a_model_with_a_wrong_setting_and_goes_on_to_the_next(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = fake_cli(tmp_path, {})

    assert _check(cli, "default", effort="ultra") == (1, 1, 0)

    assert "effort must be one of" in capsys.readouterr().out.replace("\n", " ")


@pytest.mark.parametrize("install_result", [True, False, None], ids=["installed", "install-failed", "disabled"])
def test_doctor_handles_a_missing_claude_agent_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    install_result: bool | None,
) -> None:
    installs: list[list[str]] = []
    if install_result is None:
        monkeypatch.setenv("MINDROOM_NO_AUTO_INSTALL_TOOLS", "1")
    else:
        monkeypatch.delenv("MINDROOM_NO_AUTO_INSTALL_TOOLS", raising=False)

    def install(extras: list[str]) -> bool:
        installs.append(extras)
        return install_result is True

    monkeypatch.setattr(dependencies, "check_deps_installed", lambda _: install_result is True and bool(installs))
    monkeypatch.setattr(dependencies, "_install_optional_extras", install)
    cli = fake_cli(tmp_path, {})

    assert _check(cli, "default", "opus", "haiku") == ((1, 0, 0) if install_result else (0, 1, 0))

    assert installs == ([] if install_result is None else [["claude_agent"]])
    output = capsys.readouterr().out
    if install_result:
        assert len(cli.events("spawn")) == 1
    else:
        assert output.count("Missing dependencies:") == 1
        assert "mindroom[claude_agent]" in output
        assert not cli.events("spawn")


def test_optional_dependency_check_only_never_enters_the_installer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dependencies, "check_deps_installed", lambda _dependencies: False)

    def install(*_args: object) -> bool:
        raise AssertionError

    monkeypatch.setattr(dependencies, "auto_install_optional_extra_for_import_retry", install)
    with pytest.raises(ImportError, match=r"mindroom\[claude_agent\]"):
        dependencies.ensure_optional_deps(
            ["claude-agent-sdk"],
            "claude_agent",
            fake_cli(tmp_path, {}).runtime_paths,
            auto_install=False,
        )


def test_doctor_checks_each_profile_once_and_names_the_failing_alias(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    cli = fake_cli(tmp_path, profiles={str(good): {}, str(bad): {"status_error": f"Cannot load {bad}"}})
    model = cli.model(config_dir=str(good))
    config = Config(models={"default": model, "same-profile": model, "broken-profile": cli.model(config_dir=str(bad))})

    assert _check_providers(config, cli.runtime_paths) == (1, 0, 1)

    output = capsys.readouterr().out
    assert "broken-profile" in output
    assert "Cannot load [Claude profile]" in output.replace("\n", " ")
    assert str(bad) not in output
    assert [row["config_dir"] for row in cli.events("spawn")] == [str(good), str(bad)]
    assert not cli.events("user")
