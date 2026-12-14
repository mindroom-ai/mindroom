"""Authentication and model admission on a real Copilot SDK client, without inference."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from mindroom.llm.errors import AuthenticationFailed, InvalidRequest
from tests.providers.github_copilot.fake_copilot import FOREIGN_ENV, MODEL, TOKEN
from tests.providers.github_copilot.support import fake_cli

if TYPE_CHECKING:
    from pathlib import Path

    from tests.providers.github_copilot.support import FakeCli

pytestmark = pytest.mark.asyncio


def _assert_no_session_or_prompt(cli: FakeCli, *, listed_models: bool = True) -> None:
    assert cli.rpc("connect")
    assert cli.rpc("auth.getStatus")
    assert bool(cli.rpc("models.list")) is listed_models
    assert cli.rpc("session.create") == []
    assert cli.rpc("session.send") == []
    assert cli.rpc("session.delete") == []
    [spawn] = cli.entries("spawn")
    [exit_] = cli.entries("exit")
    assert spawn["pid"] == exit_["pid"]


@pytest.mark.parametrize("token_mode", [False, True], ids=["copilot-login", "explicit-token"])
async def test_preflight_starts_a_restricted_child_in_either_credential_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    token_mode: bool,
) -> None:
    host_home = tmp_path / "operator-home"
    config_home = host_home / ".config"
    config_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(host_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-unrelated-token")
    monkeypatch.setenv(FOREIGN_ENV, "must not cross the provider boundary")
    cli = fake_cli(tmp_path)

    async with asyncio.timeout(10):
        await cli.provider(api_key=TOKEN if token_mode else None, reasoning_effort="medium").preflight()

    _assert_no_session_or_prompt(cli)
    [spawn] = cli.entries("spawn")
    assert {"--stdio", "--headless", "--no-auto-update"} <= set(spawn["args"])
    assert not spawn["foreign_env_present"]
    assert not spawn["ambient_github_token_present"]
    assert spawn["path_nonempty"]
    scratch = cli.storage / "github_copilot"
    assert str(scratch) + "/" in spawn["cwd"]
    assert list(scratch.iterdir()) == []
    if token_mode:
        assert "--no-auto-login" in spawn["args"]
        assert spawn["args"][spawn["args"].index("--auth-token-env") + 1] == "COPILOT_SDK_AUTH_TOKEN"
        assert spawn["sdk_token_matches"]
        assert spawn["disable_keytar"]
        assert spawn["xdg_config_home"] is None
        assert str(scratch) + "/" in spawn["home"]
        assert str(scratch) + "/" in spawn["copilot_home"]
    else:
        assert "--no-auto-login" not in spawn["args"]
        assert "--auth-token-env" not in spawn["args"]
        assert not spawn["sdk_token_present"]
        assert not spawn["disable_keytar"]
        assert spawn["home"] == str(host_home)
        assert spawn["xdg_config_home"] == str(config_home)
        assert spawn["copilot_home"] is None
    assert TOKEN not in spawn["args"]


async def test_signed_out_preflight_explains_login_and_skips_model_catalog(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, auth={"isAuthenticated": False, "statusMessage": "not signed in"})

    async with asyncio.timeout(10):
        with pytest.raises(AuthenticationFailed, match="copilot login"):
            await cli.provider().preflight()

    _assert_no_session_or_prompt(cli, listed_models=False)


async def test_gh_cli_authentication_without_copilot_entitlement_is_not_accepted(tmp_path: Path) -> None:
    cli = fake_cli(
        tmp_path,
        auth={"isAuthenticated": True, "authType": "gh-cli", "login": "invented-user"},
        models_error="403: synthetic account lacks Copilot model entitlement",
    )

    async with asyncio.timeout(10):
        with pytest.raises(AuthenticationFailed, match=r"gh.*entitlement") as exc:
            await cli.provider().preflight()

    assert exc.value.status_code == 403
    _assert_no_session_or_prompt(cli)


@pytest.mark.parametrize(
    ("models", "effort", "message"),
    [
        pytest.param([{**MODEL, "id": "different-model"}], None, "not available", id="not-listed"),
        pytest.param([{**MODEL, "policy": {"state": "disabled"}}], None, "not available", id="disabled-by-policy"),
        pytest.param([{**MODEL, "supportedReasoningEfforts": ["low"]}], "high", "reasoning effort", id="effort"),
        pytest.param(
            [{**MODEL, "capabilities": {"supports": {"reasoningEffort": False}}, "supportedReasoningEfforts": None}],
            "high",
            "reasoning effort",
            id="no-configurable-effort",
        ),
    ],
)
async def test_preflight_checks_the_requested_model_and_effort_in_the_account_catalog(
    tmp_path: Path,
    models: list[dict[str, object]],
    effort: str | None,
    message: str,
) -> None:
    cli = fake_cli(tmp_path, models=models)
    kwargs = {} if effort is None else {"reasoning_effort": effort}

    async with asyncio.timeout(10):
        with pytest.raises(InvalidRequest, match=message):
            await cli.provider(**kwargs).preflight()

    _assert_no_session_or_prompt(cli)
