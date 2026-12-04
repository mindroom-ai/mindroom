"""Tests for the local desktop bridge CLI lifecycle."""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
import typer
from typer.testing import CliRunner

import mindroom.cli.desktop as desktop_cli
from mindroom.cli.desktop import desktop_app
from mindroom.desktop.account_key import desktop_account_key
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy
from mindroom.desktop.bridge_session import DesktopBridgeSessionDeps, DesktopWorkerStoppedError
from mindroom.desktop.command_journal import DesktopCommandJournal, controller_journal_key, desktop_journal_path
from mindroom.desktop.login_method import DesktopLoginMethod
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    NativeFilesConfig,
    NativeShellConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host import NativeDesktopHost, desktop_host_lock
from mindroom.desktop.native_protocol import NativeProtocolError, NativeRequest
from mindroom.desktop.provider import DesktopProviderError
from mindroom.desktop.session import (
    DesktopMatrixSession,
    DesktopSessionError,
    desktop_session_path,
    load_desktop_session,
    save_desktop_session,
)
from mindroom.desktop.shell import DesktopShellError
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.conftest import test_runtime_paths as make_runtime_paths
from tests.desktop_helpers import (
    SAVED_SESSION,
    FailingSource,
    FakeMatrixOwner,
    offline_session_deps,
    runtime_paths,
)
from tests.desktop_helpers import empty_selected_root as empty_selected_root  # noqa: PLC0414
from tests.desktop_helpers import login_environment as login_environment  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

runner = CliRunner()
_RUN_ARGS = [
    "run",
    "--controller-user-id",
    "@cloud:example.org",
    "--controller-device-id",
    "CLOUD",
    "--controller-ed25519",
    "fingerprint",
    "--allow-requester",
    "@alice:example.org",
    "--allow-agent",
    "computer",
    "--allow-app",
    "com.example.Editor",
]
_PAIRING_ARGS = [
    "--code",
    "short-code",
    "--controller-user-id",
    "@computer:example.org",
    "--controller-device-id",
    "CLOUD",
    "--controller-ed25519",
    "cloud-fingerprint",
]
_SETUP_ARGS = [
    "setup",
    "--allow-agent",
    "computer",
    "--user-id",
    "@alice:example.org",
    "--homeserver",
    "https://matrix.example.org",
    *_PAIRING_ARGS,
]


@pytest.fixture
def cli_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Activate a CLI runtime rooted at `tmp_path`."""
    paths = SimpleNamespace(storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    return paths


def _stub_run_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, cloudflare_access: bool = False) -> MagicMock:
    """Stub what `desktop run` needs before the bridge starts, and return the dependency installer."""
    ensure_dependencies = MagicMock()
    monkeypatch.setattr(
        desktop_cli,
        "activate_cli_runtime",
        lambda *_args, **_kwargs: SimpleNamespace(storage_root=tmp_path),
    )
    monkeypatch.setattr("mindroom.logging_config.setup_logging", lambda **_kwargs: None)
    monkeypatch.setattr(desktop_cli, "_ensure_desktop_dependencies", ensure_dependencies)
    monkeypatch.setattr(
        "mindroom.desktop.session.load_desktop_session",
        lambda _path: replace(SAVED_SESSION, cloudflare_access=cloudflare_access),
    )
    return ensure_dependencies


def _run_config(
    *,
    roots: tuple[Path, ...],
    apps: tuple[str, ...] = (),
    shell_enabled: bool = False,
) -> NativeDesktopConfig:
    """Return the resolved configuration a terminal run passes to the bridge."""
    return NativeDesktopConfig(
        revision=1,
        enabled=True,
        controller=PinnedMatrixDevice("@cloud:example.org", "CLOUD", "fingerprint"),
        allowed_requester_ids=("@alice:example.org",),
        allowed_agent_names=("computer",),
        allowed_app_ids=apps,
        capture=NativeCaptureConfig(max_screenshot_width=1600, jpeg_quality=80),
        browser=NativeBrowserConfig(),
        files=NativeFilesConfig(roots),
        shell=NativeShellConfig(enabled=shell_enabled),
    )


def test_native_helper_command_uses_explicit_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The CLI native entry shares the same runtime identity as setup and bridge commands."""
    runtime_paths = SimpleNamespace(storage_root=tmp_path)
    activate = MagicMock(return_value=runtime_paths)
    serve = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_activate_desktop_runtime", activate)
    monkeypatch.setattr("mindroom.desktop.native_host.run_native_stdio", serve)
    result = runner.invoke(
        desktop_app,
        ["app", "--config", str(tmp_path / "config.yaml"), "--storage-path", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    activate.assert_called_once_with(tmp_path / "config.yaml", storage_path=tmp_path)
    assert serve.await_args is not None
    assert serve.await_args.args == (runtime_paths,)


@pytest.mark.parametrize(
    ("chdir", "environment"),
    [(True, {}), (False, {"MINDROOM_STORAGE_PATH": "/shared/mindroom-data"})],
    ids=["other_working_directory", "storage_override"],
)
def test_desktop_runtime_default_is_the_user_level_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    chdir: bool,
    environment: dict[str, str],
) -> None:
    """Local Desktop sessions use one user-level config across shell directories, even with a storage override."""
    activate = MagicMock(return_value=SimpleNamespace())
    if chdir:
        monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("mindroom.constants.exported_process_env", lambda: dict(environment))
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", activate)

    desktop_cli._activate_desktop_runtime(None, storage_path=None)

    activate.assert_called_once_with(Path.home() / ".mindroom" / "config.yaml", storage_path=None)


def test_login_identity_output_routes_users_to_chat_pairing(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Login must not direct users to removed authored device fields."""
    desktop_cli._print_device_identity(
        DesktopMatrixSession(
            homeserver="https://matrix.example.org",
            user_id="@laptop:example.org",
            device_id="LAPTOP",
            access_token="test-token",  # noqa: S106 - Test-only token.
        ),
        fingerprint="fingerprint",
        session_path=tmp_path / "matrix_session.json",
    )

    output = capsys.readouterr().out
    assert "/desktop setup" in output
    assert "cloud agent's desktop tool configuration" not in output


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_login_accepts_explicit_homeserver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A fresh local machine can target cloud Matrix without hidden environment setup."""
    headers_path = tmp_path / "matrix-http-headers.json"
    headers_path.write_text('{"X-Access-Client": "test-secret"}', encoding="utf-8")
    headers_path.chmod(0o600)
    login = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_login_and_save", login)
    monkeypatch.setenv("MINDROOM_DESKTOP_MATRIX_PASSWORD", "test-password")

    result = runner.invoke(
        desktop_app,
        [
            "login",
            "--user-id",
            "@laptop:example.org",
            "--homeserver",
            "https://matrix.example.org",
            "--login-method",
            "password",
            "--matrix-http-headers-file",
            str(headers_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert login.await_args is not None
    assert login.await_args.kwargs["homeserver"] == "https://matrix.example.org"
    assert login.await_args.kwargs["http_headers"] == {"X-Access-Client": "test-secret"}
    assert login.await_args.kwargs["password"] == "test-password"  # noqa: S105 - Test-only password.
    assert login.await_args.kwargs["login_token"] is None
    assert login.await_args.kwargs["cloudflare_access"] is False


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_login_uses_cloudflare_access_before_matrix_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI authentication reaches login-method discovery and persists its transport mode."""
    headers = {"cf-access-token": "access-token"}
    access_headers = MagicMock(return_value=headers)
    discover = AsyncMock(return_value=DesktopLoginMethod.PASSWORD)
    login = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.session.desktop_http_headers", access_headers)
    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", discover)
    monkeypatch.setattr(desktop_cli, "_login_and_save", login)
    monkeypatch.setenv("MINDROOM_DESKTOP_MATRIX_PASSWORD", "test-password")

    result = runner.invoke(
        desktop_app,
        [
            "login",
            "--user-id",
            "@laptop:example.org",
            "--homeserver",
            "https://matrix.example.org",
            "--cloudflare-access",
        ],
    )

    assert result.exit_code == 0, result.output
    access_headers.assert_called_once_with("https://matrix.example.org", None, cloudflare_access=True)
    assert discover.await_args is not None
    assert login.await_args is not None
    assert discover.await_args.kwargs["http_headers"] is headers
    assert login.await_args.kwargs["http_headers"] is headers
    assert login.await_args.kwargs["cloudflare_access"] is True


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_login_uses_browser_sso_without_password_or_user_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSO-only homeservers open a browser and persist the returned Matrix session."""
    login = AsyncMock()
    discover = AsyncMock(return_value=DesktopLoginMethod.SSO)
    receive_token = MagicMock(return_value="short-lived-token")
    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", discover)
    monkeypatch.setattr("mindroom.desktop.sso.receive_sso_login_token", receive_token)
    monkeypatch.setattr(desktop_cli, "_login_and_save", login)

    result = runner.invoke(
        desktop_app,
        ["login", "--homeserver", "https://matrix.example.org"],
    )

    assert result.exit_code == 0, result.output
    discover.assert_awaited_once()
    assert login.await_args is not None
    assert login.await_args.kwargs["user_id"] is None
    assert login.await_args.kwargs["password"] is None
    assert login.await_args.kwargs["login_token"] == "short-lived-token"  # noqa: S105 - Test-only token.


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_login_sso_idp_selects_sso_and_reaches_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named IdP selects SSO and is forwarded to the browser redirect."""
    login = AsyncMock()
    discover = AsyncMock(return_value=DesktopLoginMethod.SSO)
    receive_token = MagicMock(return_value="short-lived-token")
    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", discover)
    monkeypatch.setattr("mindroom.desktop.sso.receive_sso_login_token", receive_token)
    monkeypatch.setattr(desktop_cli, "_login_and_save", login)

    result = runner.invoke(
        desktop_app,
        ["login", "--homeserver", "https://matrix.example.org", "--sso-idp", "company-sso"],
    )

    assert result.exit_code == 0, result.output
    assert discover.await_args is not None
    assert discover.await_args.args[0] is DesktopLoginMethod.SSO
    assert receive_token.call_args.kwargs["idp_id"] == "company-sso"


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_password_login_requires_user_id() -> None:
    """Explicit password mode fails before prompting when its identity is missing."""
    result = runner.invoke(
        desktop_app,
        ["login", "--homeserver", "https://matrix.example.org", "--login-method", "password"],
    )

    assert result.exit_code == 1
    assert "--user-id is required" in result.output


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_pair_sends_claim_with_saved_local_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """The setup command can present its token from the already logged-in local device."""
    session = SimpleNamespace(homeserver="https://matrix.example.org", cloudflare_access=False)
    pair = AsyncMock(return_value="VERIFY123")
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", lambda _path: session)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", pair)

    result = runner.invoke(desktop_app, ["pair", *_PAIRING_ARGS])

    assert result.exit_code == 0, result.output
    assert pair.await_args is not None
    assert pair.await_args.kwargs["session"] is session
    assert pair.await_args.kwargs["code"] == "short-code"
    assert pair.await_args.kwargs["controller_user_id"] == "@computer:example.org"
    assert "!desktop confirm short-code VERIFY123" in result.output


@pytest.mark.parametrize("session_exists", [False, True])
@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_logs_in_only_when_needed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    session_exists: bool,
) -> None:
    """One setup command creates a missing session and always claims pairing."""
    session_path = tmp_path / "desktop_bridge" / "matrix_session.json"
    if session_exists:
        save_desktop_session(
            session_path,
            DesktopMatrixSession("https://matrix.example.org/", "@alice:example.org", "DESKTOP", "saved-token"),
        )
    login = MagicMock(
        side_effect=lambda **_: save_desktop_session(
            session_path,
            DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
        ),
    )
    pair = MagicMock(return_value="VERIFY123")
    monkeypatch.setattr(desktop_cli, "desktop_login", login)
    monkeypatch.setattr(desktop_cli, "_claim_pairing", pair)

    result = runner.invoke(desktop_app, _SETUP_ARGS)

    assert result.exit_code == 0, result.output
    assert login.called is not session_exists
    assert pair.call_args.kwargs["code"] == "short-code"
    assert "!desktop confirm short-code VERIFY123" in result.output


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_rotates_pairing_id_and_access_preserves_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Re-pairing with the same scope gets a new ID; editing local access keeps it."""
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    monkeypatch.setattr(desktop_cli, "_claim_pairing", MagicMock(return_value="VERIFY123"))
    path = native_config_path(tmp_path)

    setup = runner.invoke(desktop_app, _SETUP_ARGS)
    assert setup.exit_code == 0, setup.output
    first = load_native_config(path).controllers[0]
    assert first.pairing_id is not None

    repeated = runner.invoke(desktop_app, _SETUP_ARGS)
    assert repeated.exit_code == 0, repeated.output
    second = load_native_config(path).controllers[0]
    assert second.pairing_id not in {None, first.pairing_id}
    assert second == replace(first, pairing_id=second.pairing_id)

    access = runner.invoke(desktop_app, ["access", "--shell"])
    assert access.exit_code == 0, access.output
    saved = load_native_config(path)
    assert saved.shell.enabled
    assert saved.controllers == (second,)


@pytest.mark.parametrize(("content", "mode", "saved_revision"), [("{", 0o600, 0), (None, 0o644, 1)])
@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_repairs_malformed_or_exposed_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content: str | None,
    mode: int,
    saved_revision: int,
) -> None:
    """Setup saves fresh settings over a file the load error says saving can repair."""
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    path = native_config_path(tmp_path)
    if content is None:
        save_native_config(path, replace(_run_config(roots=()), revision=0), expected_revision=0)
    else:
        path.write_text(content, encoding="utf-8")
    path.chmod(mode)
    monkeypatch.setattr(desktop_cli, "_claim_pairing", MagicMock(return_value="VERIFY123"))

    result = runner.invoke(desktop_app, _SETUP_ARGS)

    assert result.exit_code == 0, result.output
    saved = load_native_config(path)
    assert saved.revision == saved_revision + 1
    assert saved.controller == PinnedMatrixDevice("@computer:example.org", "CLOUD", "cloud-fingerprint")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(("journal_state", "accepted"), [("CLOUD", True), ("OTHER", True), ("corrupt", False)])
@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_validates_journal_and_allows_additional_controllers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    journal_state: str,
    *,
    accepted: bool,
) -> None:
    """Setup accepts additional controllers against a valid v2 journal and refuses a corrupt journal before pairing."""
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    journal_path = desktop_journal_path(tmp_path)
    if journal_state == "corrupt":
        journal_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        journal_path.write_bytes(b"corrupt")
        journal_path.chmod(0o600)
    else:
        DesktopCommandJournal.load(
            journal_path,
            controller_key=controller_journal_key(
                PinnedMatrixDevice("@computer:example.org", journal_state, "cloud-fingerprint"),
            ),
        ).close()
    pair = MagicMock(return_value="VERIFY123")
    monkeypatch.setattr(desktop_cli, "_claim_pairing", pair)

    result = runner.invoke(desktop_app, _SETUP_ARGS)

    assert result.exit_code == (0 if accepted else 1), result.output
    assert pair.called is accepted
    assert native_config_path(tmp_path).exists() is accepted


@pytest.mark.parametrize("shell_enabled", [False, True])
@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_asks_for_access_while_only_a_browser_is_saved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    shell_enabled: bool,
) -> None:
    """Browser control needs a saved app, so setup asks for access until apps, folders, or shell are saved."""
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    saved = replace(
        _run_config(roots=(), shell_enabled=shell_enabled),
        revision=0,
        controllers=(
            NativeControllerEntry(
                PinnedMatrixDevice("@computer:example.org", "CLOUD", "cloud-fingerprint"),
                ("@alice:example.org",),
                ("computer",),
            ),
        ),
        browser=NativeBrowserConfig(enabled=True),
    )
    save_native_config(native_config_path(tmp_path), saved, expected_revision=0)
    monkeypatch.setattr(desktop_cli, "_claim_pairing", MagicMock(return_value="VERIFY123"))

    result = runner.invoke(desktop_app, _SETUP_ARGS)

    assert result.exit_code == 0, result.output
    assert load_native_config(native_config_path(tmp_path)).shell.enabled is shell_enabled
    assert ("open Computer access" in result.output) is not shell_enabled


@pytest.mark.parametrize(
    ("saved_homeserver", "saved_user_id"),
    [
        ("https://staging.example.org", "@alice:example.org"),
        ("https://matrix.example.org", "@other:example.org"),
    ],
)
@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_rejects_saved_session_for_another_account(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    saved_homeserver: str,
    saved_user_id: str,
) -> None:
    """A saved session for another homeserver or user cannot silently receive this pairing."""
    session_path = tmp_path / "desktop_bridge" / "matrix_session.json"
    save_desktop_session(
        session_path,
        DesktopMatrixSession(saved_homeserver, saved_user_id, "DESKTOP", "saved-token"),
    )
    login = MagicMock()
    pair = MagicMock()
    monkeypatch.setattr(desktop_cli, "desktop_login", login)
    monkeypatch.setattr(desktop_cli, "_claim_pairing", pair)

    result = runner.invoke(desktop_app, _SETUP_ARGS)

    assert result.exit_code == 1
    assert "--storage-path" in result.output
    assert saved_homeserver in result.output
    assert not login.called
    assert not pair.called


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_compares_saved_session_with_default_homeserver(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without --homeserver, setup compares the saved session with the homeserver login would use."""
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://staging.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    pair = MagicMock()
    monkeypatch.setattr(
        "mindroom.constants.runtime_matrix_homeserver",
        lambda _runtime_paths: "https://matrix.example.org",
    )
    monkeypatch.setattr(desktop_cli, "_claim_pairing", pair)

    result = runner.invoke(desktop_app, ["setup", "--allow-agent", "computer", *_PAIRING_ARGS])

    assert result.exit_code == 1
    assert "https://staging.example.org" in result.output
    assert not pair.called


@pytest.mark.parametrize("inside_tmux", [False, True])
def test_missing_macos_permission_says_to_restart_the_terminal_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    inside_tmux: bool,
) -> None:
    """A granted but not yet applied permission is the common case, so the restart comes first."""
    monkeypatch.setattr("mindroom.desktop.provider.request_macos_desktop_permissions", lambda: ("Accessibility",))
    if inside_tmux:
        monkeypatch.setenv("TMUX", "/private/tmp/tmux-501/default,1,0")
    else:
        monkeypatch.delenv("TMUX", raising=False)

    with pytest.raises(DesktopProviderError) as raised:
        desktop_cli._request_required_desktop_permissions()

    message = str(raised.value)
    assert message.startswith("macOS has not applied Accessibility permission")
    assert "already listed and enabled" in message
    assert "Cmd-Q" in message
    assert ("tmux kill-server" in message) is inside_tmux


def test_desktop_run_loads_matrix_http_headers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Long-running sync receives the same proxy headers as one-time login."""
    headers_path = tmp_path / "matrix-http-headers.json"
    headers_path.write_text('{"X-Access-Client": "test-secret"}', encoding="utf-8")
    headers_path.chmod(0o600)
    bridge = AsyncMock()
    ensure_dependencies = _stub_run_command(monkeypatch, tmp_path)
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)

    result = runner.invoke(desktop_app, [*_RUN_ARGS, "--matrix-http-headers-file", str(headers_path)])

    assert result.exit_code == 0, result.output
    ensure_dependencies.assert_called_once_with(SimpleNamespace(storage_root=tmp_path))
    assert bridge.await_args is not None
    assert bridge.await_args.kwargs["http_headers"] == {"X-Access-Client": "test-secret"}


@pytest.mark.parametrize("shell_enabled", [False, True])
def test_desktop_run_refuses_a_saved_browser_without_apps_folders_or_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    shell_enabled: bool,
) -> None:
    """A browser alone cannot be controlled without a saved app, so the run says what to choose instead of starting."""
    save_native_config(
        native_config_path(tmp_path),
        replace(
            _run_config(roots=(), shell_enabled=shell_enabled),
            revision=0,
            browser=NativeBrowserConfig(enabled=True),
        ),
        expected_revision=0,
    )
    bridge = AsyncMock()
    _stub_run_command(monkeypatch, tmp_path)
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)

    result = runner.invoke(desktop_app, ["run"])

    assert result.exit_code == (0 if shell_enabled else 1), result.output
    assert bridge.await_count == int(shell_enabled)
    assert ("Choose and save apps, folders, or shell access" in result.output) is not shell_enabled


def test_desktop_run_restores_saved_cloudflare_access_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One-time login choice automatically applies to later bridge runs."""
    headers = MagicMock()
    access_headers = MagicMock(return_value=headers)
    bridge = AsyncMock()
    _stub_run_command(monkeypatch, tmp_path, cloudflare_access=True)
    monkeypatch.setattr("mindroom.desktop.session.desktop_http_headers", access_headers)
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)

    result = runner.invoke(desktop_app, _RUN_ARGS)

    assert result.exit_code == 0, result.output
    access_headers.assert_called_once_with("https://matrix.example.org", None, cloudflare_access=True)
    assert bridge.await_args is not None
    assert bridge.await_args.kwargs["http_headers"] is headers


def test_desktop_dependencies_use_optional_extra_auto_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Desktop startup reuses optional-extra installation, including macOS frameworks."""
    ensure = MagicMock()
    runtime_paths = make_runtime_paths(tmp_path)
    monkeypatch.setattr(desktop_cli.sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.tool_system.dependencies.ensure_optional_deps", ensure)

    desktop_cli._ensure_desktop_dependencies(runtime_paths)

    ensure.assert_called_once_with(
        [
            "pyautogui",
            "pyobjc-framework-applicationservices",
            "pyobjc-framework-cocoa",
        ],
        "desktop",
        runtime_paths,
    )


def test_desktop_dependency_install_failure_is_provider_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Disabled or failed auto-install keeps the existing desktop-domain CLI error."""
    monkeypatch.setattr(desktop_cli.sys, "platform", "linux")
    monkeypatch.setattr(
        "mindroom.tool_system.dependencies.ensure_optional_deps",
        MagicMock(side_effect=ImportError("install mindroom[desktop]")),
    )

    with pytest.raises(DesktopProviderError, match=r"mindroom\[desktop\]"):
        desktop_cli._ensure_desktop_dependencies(make_runtime_paths(tmp_path))


@pytest.mark.parametrize(
    ("enabled", "executable"),
    [(False, "Brave"), (True, "missing-brave")],
    ids=["without_extension_mode", "missing_path"],
)
def test_browser_profile_paths_need_extension_mode_and_must_exist(
    tmp_path: Path,
    *,
    enabled: bool,
    executable: str,
) -> None:
    """Profile options are never silently ignored, and bad local paths fail before Matrix login and sync startup."""
    with pytest.raises(typer.Exit) as exc_info:
        desktop_cli._validate_browser_options(
            enabled=enabled,
            executable_path=tmp_path / executable,
            user_data_dir=None,
        )

    assert exc_info.value.exit_code == 2


@pytest.mark.usefixtures("cli_runtime")
def test_login_command_preserves_unexpected_environment_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session persistence failures remain distinguishable from expected login errors."""
    monkeypatch.setattr(desktop_cli, "_login_and_save", AsyncMock(side_effect=PermissionError("test write failure")))
    monkeypatch.setenv("MINDROOM_DESKTOP_MATRIX_PASSWORD", "test-password")

    result = runner.invoke(
        desktop_app,
        [
            "login",
            "--user-id",
            "@laptop:example.org",
            "--homeserver",
            "https://matrix.example.org",
            "--login-method",
            "password",
        ],
    )

    assert isinstance(result.exception, PermissionError)


@pytest.mark.usefixtures("cli_runtime")
def test_run_command_preserves_unexpected_environment_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected session I/O errors are not flattened into a friendly domain failure."""
    monkeypatch.setattr("mindroom.logging_config.setup_logging", lambda **_kwargs: None)

    def denied(_path: Path) -> None:
        message = "test session permission failure"
        raise PermissionError(message)

    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", denied)

    result = runner.invoke(desktop_app, _RUN_ARGS)

    assert isinstance(result.exception, PermissionError)


@pytest.mark.parametrize("app_id", ["chat.mindroom.menubar", "chat.mindroom.desktophelper"])
@pytest.mark.usefixtures("cli_runtime")
def test_run_refuses_mindroom_itself_as_a_one_run_app(
    monkeypatch: pytest.MonkeyPatch,
    app_id: str,
) -> None:
    """MindRoom's windows grant shell auto-approval and control, so `--allow-app` cannot name them for a run."""
    bridge = AsyncMock()
    monkeypatch.setattr("mindroom.logging_config.setup_logging", lambda **_kwargs: None)
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)

    result = runner.invoke(desktop_app, [*_RUN_ARGS, "--allow-app", app_id])

    assert result.exit_code == 1
    assert f"control MindRoom itself ({app_id})" in " ".join(result.output.split())
    bridge.assert_not_awaited()


def _offline_run_deps(
    owner: FakeMatrixOwner,
    prepare_client: Callable[[nio.AsyncClient, PinnedMatrixDevice], Awaitable[None]] | None = None,
) -> desktop_cli._BridgeRunDeps:
    """Run the terminal bridge against a fake Matrix owner whose controller check passes unless told otherwise."""
    return desktop_cli._BridgeRunDeps(session=offline_session_deps(owner, prepare_client))


def _run_offline(
    tmp_path: Path,
    config: NativeDesktopConfig,
    deps: desktop_cli._BridgeRunDeps,
    *,
    allow_control: bool = False,
    shell_auto_approve_minutes: int | None = None,
) -> Coroutine[object, object, None]:
    """Return the terminal bridge run for the saved session with a 15-minute control lease."""
    return desktop_cli._run_bridge(
        runtime_paths=runtime_paths(tmp_path),
        session=SAVED_SESSION,
        config=config,
        allow_control=allow_control,
        lease_minutes=15,
        shell_auto_approve_minutes=shell_auto_approve_minutes,
        deps=deps,
    )


@pytest.mark.asyncio
async def test_run_without_shell_skips_shell_prompt_and_login_capture_and_fails_when_a_worker_returns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """The control lease lasts the chosen minutes, and a worker returning on its own is never a clean exit."""
    policies: list[DesktopBridgePolicy] = []

    class Bridge(DesktopBridge):
        def __post_init__(self) -> None:
            super().__post_init__()
            policies.append(self.policy)

        async def run(self) -> None:
            return

    owner = FakeMatrixOwner()
    monkeypatch.setitem(sys.modules, "mindroom.desktop.shell_prompt", None)
    monkeypatch.setitem(sys.modules, "mindroom.desktop.login_environment", None)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", Bridge)

    with pytest.raises(DesktopWorkerStoppedError):
        await _run_offline(
            tmp_path,
            _run_config(roots=(empty_selected_root,)),
            _offline_run_deps(owner),
            allow_control=True,
        )

    # Stopping the bridge revokes control, so the lease is read as the run started it.
    [policy] = policies
    assert policy.allow_control is True
    assert policy.control_lease_expires_at_ms is not None
    assert 14 * 60 < policy.control_lease_expires_at_ms / 1000 - time.time() <= 15 * 60
    assert owner.closed.is_set()
    assert owner.client.to_device_callbacks == []


def test_desktop_run_reports_a_stopped_worker_as_a_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A run whose worker stopped on its own exits non-zero with the reason instead of looking like a clean stop."""
    _stub_run_command(monkeypatch, tmp_path)
    monkeypatch.setattr(desktop_cli, "_run_bridge", AsyncMock(side_effect=DesktopWorkerStoppedError()))

    result = runner.invoke(desktop_app, _RUN_ARGS)

    assert result.exit_code == 1
    assert "Desktop bridge failed: A desktop worker stopped unexpectedly." in " ".join(result.output.split())


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["transport_failure", "cancellation"])
async def test_cli_drains_native_work_before_releasing_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_selected_root: Path,
    shutdown: str,
) -> None:
    """Neither transport failure nor cancellation may release ownership over live input."""
    started = asyncio.Event()
    shutdown_started = asyncio.Event()
    release_native = threading.Event()
    native_finished = threading.Event()
    loop = asyncio.get_running_loop()

    def native_action() -> None:
        loop.call_soon_threadsafe(started.set)
        release_native.wait(5)
        native_finished.set()

    class ActiveBridge(DesktopBridge):
        async def run(self) -> None:
            async with self._execution_lock:
                await asyncio.to_thread(native_action)
            await asyncio.Event().wait()

        async def stop(self) -> None:
            shutdown_started.set()
            await super().stop()

    class Owner(FakeMatrixOwner):
        async def close(self) -> None:
            shutdown_started.set()
            await super().close()

    source = FailingSource()
    owner = Owner(source=source)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ActiveBridge)
    task = asyncio.create_task(
        _run_offline(tmp_path, _run_config(roots=(empty_selected_root,)), _offline_run_deps(owner)),
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        if shutdown == "cancellation":
            task.cancel()
        else:
            source.fail.set()
        await asyncio.wait_for(shutdown_started.wait(), 2)
        assert not owner.closed.is_set()
        assert not native_finished.is_set()
        assert not task.done()
        release_native.set()
        expected = asyncio.CancelledError if shutdown == "cancellation" else RuntimeError
        with pytest.raises(expected):
            await task
        assert native_finished.is_set()
        assert owner.closed.is_set()
    finally:
        release_native.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("apps", "expected_calls"),
    [((), ["open"]), (("com.example.Editor",), ["permissions", "open"])],
)
async def test_only_application_access_requests_gui_permissions_before_matrix_opens(
    tmp_path: Path,
    empty_selected_root: Path,
    apps: tuple[str, ...],
    expected_calls: list[str],
) -> None:
    """Applications need macOS GUI permissions before Matrix opens; folder and shell access never ask for them."""
    calls: list[str] = []

    async def unavailable_matrix(*_args: object) -> NoReturn:
        calls.append("open")
        msg = "Matrix unavailable"
        raise ConnectionError(msg)

    deps = desktop_cli._BridgeRunDeps(
        request_permissions=lambda: calls.append("permissions"),
        session=DesktopBridgeSessionDeps(open_client=unavailable_matrix),
    )
    with pytest.raises(ConnectionError, match="Matrix unavailable"):
        await _run_offline(tmp_path, _run_config(apps=apps, roots=(empty_selected_root,), shell_enabled=True), deps)

    assert calls == expected_calls


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_folder_and_shell_bridge_revokes_shell_access_on_stop(
    tmp_path: Path,
    empty_selected_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A terminal bridge serves folders and shell without a GUI provider, and stopping it ends the local grant."""
    prepared = asyncio.Event()

    async def prepare_client(*_args: object) -> None:
        prepared.set()

    owner = FakeMatrixOwner()
    task = asyncio.create_task(
        _run_offline(
            tmp_path,
            _run_config(roots=(empty_selected_root,), shell_enabled=True),
            _offline_run_deps(owner, prepare_client),
            shell_auto_approve_minutes=5,
        ),
    )
    try:
        await asyncio.wait_for(prepared.wait(), 5)
        # The run registers exactly one admission callback: the built bridge's.
        [registration] = owner.client.to_device_callbacks
        bridge = registration.func.__self__
        assert isinstance(bridge, DesktopBridge)
        shell_status = bridge.local_status()["shell"]
        assert isinstance(shell_status, dict)
        assert 290 < shell_status["auto_approve_remaining_seconds"] <= 300
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    shell = bridge.shell
    assert shell is not None
    assert shell.status()["auto_approve_remaining_seconds"] == 0
    with pytest.raises(DesktopShellError, match="closed"):
        shell.grant(60)
    assert owner.client.to_device_callbacks == []
    output = " ".join(capsys.readouterr().out.split())
    assert "Applications: none" in output
    assert f"Read-only folders: {empty_selected_root}" in output
    assert "every locally allowed requester and agent" in output
    assert "for 5 minutes" in output
    assert "observe-only" not in output


@pytest.mark.asyncio
@pytest.mark.usefixtures("login_environment")
async def test_terminal_approver_stops_reading_before_the_bridge_settles_pending_approval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_selected_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stopping a shell run cancels terminal approval first, then drains the bridge and reports the revoked grant."""
    lifecycle: list[str] = []
    approving = asyncio.Event()

    class Bridge(DesktopBridge):
        async def stop(self) -> None:
            lifecycle.append("bridge_stop")
            await super().stop()

    async def approvals(*_args: object, **_kwargs: object) -> None:
        approving.set()
        try:
            await asyncio.Event().wait()
        finally:
            lifecycle.append("approvals_stopped")

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", Bridge)
    monkeypatch.setattr("mindroom.desktop.shell_prompt.serve_terminal_shell_approvals", approvals)
    config = _run_config(roots=(empty_selected_root,), shell_enabled=True)
    task = asyncio.create_task(_run_offline(tmp_path, config, _offline_run_deps(FakeMatrixOwner())))
    await asyncio.wait_for(approving.wait(), 5)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert lifecycle == ["approvals_stopped", "bridge_stop"]
    assert "Shell access revoked; pending and running shell commands were stopped." in capsys.readouterr().out


@pytest.fixture
def narrow_runtime(cli_runtime: SimpleNamespace, narrow_markup_dir: Path) -> Path:
    """Root the CLI runtime at a folder whose path Rich would read as markup, with the CLI at 80 columns."""
    cli_runtime.storage_root = narrow_markup_dir
    return narrow_markup_dir


def test_desktop_login_prints_the_session_and_errors_whole_on_one_line(
    narrow_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Login prints its session path and IPv6 user ID, and each error on stderr, as written and whole on one line."""
    text = str(narrow_runtime)
    session_path = narrow_runtime / "desktop_bridge" / "matrix_session.json"
    session = DesktopMatrixSession("https://matrix.example.org", "@laptop:[fe80::1]", "LAPTOP", "saved-token")
    save_desktop_session(session_path, session)
    monkeypatch.setattr(
        desktop_cli,
        "_login_and_save",
        AsyncMock(side_effect=DesktopSessionError(f"Cannot save {text}")),
    )
    monkeypatch.setenv("MINDROOM_DESKTOP_MATRIX_PASSWORD", "test-password")
    login = ["login", "--user-id", "@laptop:example.org", "--homeserver", "https://matrix.example.org"]

    existing = runner.invoke(desktop_app, login).stderr.splitlines()
    failed = runner.invoke(desktop_app, [*login, "--login-method", "password", "--replace"]).stderr.splitlines()
    desktop_cli._print_device_identity(session, fingerprint="fingerprint", session_path=session_path)

    assert f"Error: Session already exists at {session_path}. Use --replace explicitly." in existing
    assert f"Desktop login failed: Cannot save {text}" in failed
    identity = capsys.readouterr().out.splitlines()
    assert f"  Session: {session_path}" in identity
    assert "  User: @laptop:[fe80::1]" in identity


def test_desktop_pair_setup_and_access_print_their_errors_whole_on_one_line(
    narrow_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairing, setup, a saved session for another account, and an access update print each error whole."""
    text = str(narrow_runtime)
    session_path = narrow_runtime / "desktop_bridge" / "matrix_session.json"
    own_session = DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "token")
    save_desktop_session(session_path, own_session)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(side_effect=ValueError(f"Cannot pair {text}")))
    paired = runner.invoke(desktop_app, ["pair", *_PAIRING_ARGS]).stderr.splitlines()
    session_path.write_text("{", encoding="utf-8")
    unreadable = runner.invoke(desktop_app, _SETUP_ARGS).stderr.splitlines()
    other_homeserver = f"https://matrix.example.org{text}"
    save_desktop_session(session_path, replace(own_session, homeserver=other_homeserver))
    mismatched = runner.invoke(desktop_app, _SETUP_ARGS).stderr.splitlines()
    save_desktop_session(session_path, own_session)
    monkeypatch.setattr(desktop_cli, "_claim_pairing", MagicMock(side_effect=ValueError(f"Cannot save {text}")))
    unsaved = runner.invoke(desktop_app, _SETUP_ARGS).stderr.splitlines()
    monkeypatch.setattr(
        "mindroom.desktop.native_config.load_native_config",
        MagicMock(side_effect=NativeConfigError("invalid_config", f"Bad {text}")),
    )
    access = runner.invoke(desktop_app, ["access", "--shell"]).stderr.splitlines()

    assert f"Desktop pairing failed: Cannot pair {text}" in paired
    assert any(line.startswith("Desktop setup failed: ") and str(session_path) in line for line in unreadable)
    assert (
        f"Desktop setup failed: The saved session at {session_path} belongs to @alice:example.org on "
        f"{other_homeserver}, not @alice:example.org on https://matrix.example.org. Pass --storage-path for a "
        "separate setup, or run 'mindroom desktop login --replace' to replace the saved session."
    ) in mismatched
    assert f"Desktop setup failed: Cannot save {text}" in unsaved
    assert f"Desktop access update failed: Bad {text}" in access


def test_desktop_run_prints_its_errors_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed bridge and missing browser profile paths print their error and path whole on one line."""
    text = str(narrow_markup_dir)
    _stub_run_command(monkeypatch, narrow_markup_dir)
    monkeypatch.setattr(desktop_cli, "_run_bridge", AsyncMock(side_effect=ValueError(f"Cannot read {text}")))

    failed = runner.invoke(desktop_app, _RUN_ARGS).stderr.splitlines()
    for executable, profile in ((narrow_markup_dir / "browser", None), (None, narrow_markup_dir / "profile")):
        with pytest.raises(typer.Exit):
            desktop_cli._validate_browser_options(enabled=True, executable_path=executable, user_data_dir=profile)

    assert f"Desktop bridge failed: Cannot read {text}" in failed
    errors = capsys.readouterr().err.splitlines()
    assert f"Error: Browser executable does not exist: {narrow_markup_dir / 'browser'}" in errors
    assert f"Error: Browser user-data directory does not exist: {narrow_markup_dir / 'profile'}" in errors


@pytest.mark.usefixtures("narrow_runtime")
def test_desktop_login_prints_the_sso_url_whole_on_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a browser, the SSO URL to open is longer than the terminal is wide and still copies whole."""
    url = f"https://matrix.example.org/_matrix/client/v3/login/sso/redirect?redirectUrl={'http%3A%2F%2F127.0.0.1' * 4}"

    def receive_token(*_args: object, announce: Callable[[str], None], **_kwargs: object) -> str:
        announce(f"Waiting for Matrix SSO. Press Ctrl-C to cancel.\nOpen this URL in a browser:\n{url}")
        return "short-lived-token"

    monkeypatch.setattr(
        "mindroom.desktop.session.resolve_desktop_login_method",
        AsyncMock(return_value=DesktopLoginMethod.SSO),
    )
    monkeypatch.setattr("mindroom.desktop.sso.receive_sso_login_token", receive_token)
    monkeypatch.setattr(desktop_cli, "_login_and_save", AsyncMock())

    result = runner.invoke(desktop_app, ["login", "--homeserver", "https://matrix.example.org"])

    assert result.exit_code == 0, result.output
    assert url in result.stdout.splitlines()


def test_desktop_plain_lines_keep_emoji_codes_as_written(capsys: pytest.CaptureFixture[str]) -> None:
    """Saved folders and requesters print as written, even when a name looks like an emoji code."""
    desktop_cli._print_plain("  Read-only folders: /home/me/:rocket:-notes")

    assert capsys.readouterr().out == "  Read-only folders: /home/me/:rocket:-notes\n"


@pytest.mark.usefixtures("cli_runtime")
def test_desktop_setup_single_replace_multi_rotate_and_multi_refusal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """CLI setup replaces <=1 controller cleanly, rotates matching multi-controller user, and refuses brand-new multi user."""
    session_path = tmp_path / "desktop_bridge" / "matrix_session.json"
    save_desktop_session(
        session_path,
        DesktopMatrixSession("https://matrix.example.org", "@alice:example.org", "DESKTOP", "saved-token"),
    )
    ctrl_a = PinnedMatrixDevice("@computer:example.org", "CLOUD_A", "fp-a")
    ctrl_a_rot = PinnedMatrixDevice("@computer:example.org", "CLOUD_A2", "fp-a2")
    ctrl_b = PinnedMatrixDevice("@coder:example.org", "CLOUD_B", "fp-b")
    ctrl_c = PinnedMatrixDevice("@researcher:example.org", "CLOUD_C", "fp-c")
    config_file = native_config_path(tmp_path)
    initial = NativeDesktopConfig(
        revision=0,
        enabled=True,
        controller=ctrl_a,
        allowed_requester_ids=("@alice:example.org",),
        allowed_agent_names=("computer",),
        allowed_app_ids=("com.apple.TextEdit",),
        capture=NativeCaptureConfig(max_screenshot_width=1280, jpeg_quality=72),
        browser=NativeBrowserConfig(enabled=True, timeout_seconds=45),
        files=NativeFilesConfig((empty_selected_root,)),
        shell=NativeShellConfig(enabled=True),
    )
    save_native_config(config_file, initial, expected_revision=0)
    claim_mock = MagicMock(return_value="VERIFY456")
    monkeypatch.setattr(desktop_cli, "_claim_pairing", claim_mock)

    # 1. Single-controller rotation (same user_id) replaces cleanly (no dead retired device) and keeps capabilities.
    rotate_single = runner.invoke(
        desktop_app,
        [
            "setup",
            "--homeserver",
            "https://matrix.example.org",
            "--code",
            "code-a2",
            "--controller-user-id",
            ctrl_a_rot.user_id,
            "--controller-device-id",
            ctrl_a_rot.device_id,
            "--controller-ed25519",
            ctrl_a_rot.ed25519,
            "--allow-agent",
            "computer",
        ],
    )
    assert rotate_single.exit_code == 0, rotate_single.output
    assert "!desktop confirm code-a2 VERIFY456" in rotate_single.output
    after_single_rotate = load_native_config(config_file)
    assert [entry.controller for entry in after_single_rotate.controllers] == [ctrl_a_rot]
    assert after_single_rotate.allowed_app_ids == ("com.apple.TextEdit",)
    assert after_single_rotate.capture == initial.capture
    assert after_single_rotate.browser == initial.browser
    assert after_single_rotate.files == initial.files
    assert after_single_rotate.shell == initial.shell

    # 2. Single-controller switch (different user_id) replaces cleanly and resets saved local access.
    switch_single = runner.invoke(
        desktop_app,
        [
            "setup",
            "--homeserver",
            "https://matrix.example.org",
            "--code",
            "code-b",
            "--controller-user-id",
            ctrl_b.user_id,
            "--controller-device-id",
            ctrl_b.device_id,
            "--controller-ed25519",
            ctrl_b.ed25519,
            "--allow-agent",
            "coder",
        ],
    )
    assert switch_single.exit_code == 0, switch_single.output
    assert "!desktop confirm code-b VERIFY456" in switch_single.output
    after_switch = load_native_config(config_file)
    assert [entry.controller for entry in after_switch.controllers] == [ctrl_b]
    assert after_switch.allowed_app_ids == ()
    assert after_switch.files.roots == ()
    assert after_switch.shell.enabled is False

    # 3. Multi-controller config saved via upsert_controller (controllers [A, B]) with folders/shell.
    multi = NativeDesktopConfig(
        revision=after_switch.revision,
        enabled=True,
        controllers=(
            NativeControllerEntry(ctrl_a, ("@alice:example.org",), ("computer",)),
            after_switch.controllers[0],
        ),
        allowed_app_ids=("com.apple.TextEdit",),
        capture=initial.capture,
        browser=initial.browser,
        files=initial.files,
        shell=initial.shell,
    )
    save_native_config(config_file, multi, expected_revision=after_switch.revision)

    # Rotating A in place preserves B and saved folders/shell/capture/browser.
    rotate_multi = runner.invoke(
        desktop_app,
        [
            "setup",
            "--homeserver",
            "https://matrix.example.org",
            "--code",
            "code-a-multi",
            "--controller-user-id",
            ctrl_a_rot.user_id,
            "--controller-device-id",
            ctrl_a_rot.device_id,
            "--controller-ed25519",
            ctrl_a_rot.ed25519,
            "--allow-agent",
            "computer",
            "--allow-app",
            "com.apple.Notes",
        ],
    )
    assert rotate_multi.exit_code == 0, rotate_multi.output
    assert "!desktop confirm code-a-multi VERIFY456" in rotate_multi.output
    after_multi_rotate = load_native_config(config_file)
    assert [entry.controller for entry in after_multi_rotate.controllers] == [ctrl_a_rot, ctrl_b]
    assert after_multi_rotate.controllers[1] == after_switch.controllers[0]
    assert after_multi_rotate.allowed_app_ids == ("com.apple.Notes",)
    assert after_multi_rotate.capture == initial.capture
    assert after_multi_rotate.browser == initial.browser
    assert after_multi_rotate.files == initial.files
    assert after_multi_rotate.shell == initial.shell

    # 4. Brand-new user_id C when multiple controllers already exist is cleanly refused without claiming or mutating config.
    before_refusal = config_file.read_bytes()
    claim_mock.reset_mock()
    add_c = runner.invoke(
        desktop_app,
        [
            "setup",
            "--homeserver",
            "https://matrix.example.org",
            "--code",
            "code-c",
            "--controller-user-id",
            ctrl_c.user_id,
            "--controller-device-id",
            ctrl_c.device_id,
            "--controller-ed25519",
            ctrl_c.ed25519,
            "--allow-agent",
            "researcher",
        ],
    )
    assert add_c.exit_code == 1
    assert "Multiple controllers are configured; use upsert_controller" in add_c.output
    claim_mock.assert_not_called()
    assert config_file.read_bytes() == before_refusal


def test_desktop_run_holds_host_lock_and_refuses_when_already_locked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`mindroom desktop run` holds host.lock for its lifetime and fails clearly if another host holds it."""
    _stub_run_command(monkeypatch, tmp_path)

    # 1. Refuses to start when another host holds host.lock.
    blocked_bridge = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_run_bridge", blocked_bridge)
    with desktop_host_lock(tmp_path):
        blocked = runner.invoke(desktop_app, _RUN_ARGS)
    assert blocked.exit_code == 1
    assert "Another MindRoom app" in blocked.output
    blocked_bridge.assert_not_awaited()

    # 2. Holds host.lock while running and releases it on exit.
    observed_locked = False

    async def assert_lock_held(**_kwargs: object) -> None:
        nonlocal observed_locked
        with pytest.raises(NativeProtocolError) as exc, desktop_host_lock(tmp_path):
            pass
        assert exc.value.code == "already_running"
        observed_locked = True

    monkeypatch.setattr(desktop_cli, "_run_bridge", assert_lock_held)
    ok = runner.invoke(desktop_app, _RUN_ARGS)
    assert ok.exit_code == 0, ok.output
    assert observed_locked is True

    # Lock is released once `desktop run` exits.
    with desktop_host_lock(tmp_path):
        pass


def test_desktop_run_accepts_jpeg_quality_20_and_rejects_19(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI --jpeg-quality honors 20..95 consistently with saved native configs."""
    _stub_run_command(monkeypatch, tmp_path)
    run_bridge = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_run_bridge", run_bridge)

    ok = runner.invoke(desktop_app, [*_RUN_ARGS, "--jpeg-quality", "20"])
    assert ok.exit_code == 0, ok.output
    assert run_bridge.await_args is not None
    assert run_bridge.await_args.kwargs["config"].capture.jpeg_quality == 20

    bad = runner.invoke(desktop_app, [*_RUN_ARGS, "--jpeg-quality", "19"])
    assert bad.exit_code == 2


@pytest.mark.parametrize("protection", ["invalid-config", "named-slot", "multi-slot-switch"])
def test_cli_replace_rejects_a_different_account_before_opening_crypto(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    protection: str,
) -> None:
    """Do not replace an unreadable setup or silently switch on a multi-slot device."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    path = desktop_session_path(paths)
    save_desktop_session(path, SAVED_SESSION)
    next_user = "@other:example.org"
    config = replace(_run_config(roots=(tmp_path,), shell_enabled=True), revision=0)
    save_native_config(native_config_path(tmp_path), config, expected_revision=0)
    NativeDesktopHost(paths, helper_version="1")
    if protection != "invalid-config":
        sibling_user = next_user if protection == "named-slot" else "@sibling:example.org"
        target_key = desktop_account_key(SAVED_SESSION.homeserver, sibling_user)
        root = tmp_path / "desktop_bridge" / "accounts" / target_key
        save_native_config(native_config_path(root), config, expected_revision=0)
    else:
        native_config_path(tmp_path).write_text("invalid")
    original = path.read_bytes()
    _stub_replacement_sso(monkeypatch, next_user)
    open_owned = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.session._open_owned_session", open_owned)

    result = runner.invoke(desktop_app, ["login", "--replace", "--homeserver", SAVED_SESSION.homeserver])

    assert result.exit_code == 1
    messages = {
        "invalid-config": "Repair the legacy desktop configuration",
        "named-slot": "matches a separate desktop account",
        "multi-slot-switch": "multiple desktop accounts",
    }
    assert messages[protection] in result.output
    assert path.read_bytes() == original
    open_owned.assert_not_awaited()


def _stub_replacement_sso(monkeypatch: pytest.MonkeyPatch, user_id: str) -> None:
    discover = AsyncMock(return_value=DesktopLoginMethod.SSO)
    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", discover)
    monkeypatch.setattr("mindroom.desktop.sso.receive_sso_login_token", lambda *_args, **_kwargs: "fixture-sso")
    login = nio.LoginResponse(user_id, "NEW", "fixture-auth")
    monkeypatch.setattr(nio.AsyncClient, "login", AsyncMock(return_value=login))


@pytest.mark.parametrize("session_state", ["pinned", "unreadable", "missing"])
def test_cli_replace_revokes_legacy_access_before_switching_accounts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    session_state: str,
) -> None:
    """Explicit replacement on a stopped, single-slot device does not inherit permissions."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    path = desktop_session_path(paths)
    config_path = native_config_path(tmp_path)
    config = replace(
        _run_config(roots=(tmp_path,), apps=("com.example.Editor",), shell_enabled=True),
        revision=0,
        browser=NativeBrowserConfig(enabled=True),
    )
    original = save_native_config(config_path, config, expected_revision=0)
    if session_state == "pinned":
        save_desktop_session(path, SAVED_SESSION)
    elif session_state == "unreadable":
        path.write_text("invalid")
    host = NativeDesktopHost(paths, helper_version="1")
    binding = path.with_name("legacy_account_key.json")
    assert binding.exists() is (session_state == "pinned")
    next_user = "@other:example.org"
    _stub_replacement_sso(monkeypatch, next_user)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    args = ["login", "--homeserver", SAVED_SESSION.homeserver]

    assert runner.invoke(desktop_app, args).exit_code == 1
    with desktop_host_lock(tmp_path):
        locked = runner.invoke(desktop_app, [*args, "--replace"])
    assert locked.exit_code == 1
    assert "Another MindRoom app" in locked.output
    if session_state == "pinned":
        assert load_desktop_session(path) == SAVED_SESSION
    assert load_native_config(config_path) == original

    def save_replacement(path: Path, replacement: DesktopMatrixSession) -> None:
        assert not binding.exists()
        config = load_native_config(config_path)
        assert not config.enabled
        assert not config.controllers
        assert not config.has_local_capability
        assert config.browser == NativeBrowserConfig()
        save_desktop_session(path, replacement)

    monkeypatch.setattr("mindroom.desktop.session.save_desktop_session", save_replacement)
    result = runner.invoke(desktop_app, [*args, "--replace"])
    assert result.exit_code == 0, result.output
    assert load_desktop_session(path).user_id == next_user
    assert not binding.exists()
    assert cast("dict[str, object]", host.status()["accounts"]).keys() == {
        desktop_account_key(SAVED_SESSION.homeserver, next_user),
    }


def test_cli_replace_rotates_same_legacy_account_with_named_sibling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI explicitly targets legacy storage and need not route to a sibling for rotation."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    path = desktop_session_path(paths)
    save_desktop_session(path, SAVED_SESSION)
    config = replace(_run_config(roots=(tmp_path,), shell_enabled=True), revision=0)
    config_path = native_config_path(tmp_path)
    original = save_native_config(config_path, config, expected_revision=0)
    NativeDesktopHost(paths, helper_version="1")
    binding = path.with_name("legacy_account_key.json")
    pinned = binding.read_bytes()
    sibling = replace(SAVED_SESSION, user_id="@sibling:example.org", device_id="SIBLING")
    sibling_root = path.parent / "accounts" / desktop_account_key(sibling.homeserver, sibling.user_id)
    sibling_path = desktop_session_path(replace(paths, storage_root=sibling_root))
    sibling_config = native_config_path(sibling_root)
    save_desktop_session(sibling_path, sibling)
    sibling_saved = save_native_config(sibling_config, config, expected_revision=0)
    _stub_replacement_sso(monkeypatch, SAVED_SESSION.user_id)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())

    result = runner.invoke(desktop_app, ["login", "--replace", "--homeserver", SAVED_SESSION.homeserver])

    assert result.exit_code == 0, result.output
    rotated = load_desktop_session(path)
    assert (rotated.user_id, rotated.device_id) == (SAVED_SESSION.user_id, "NEW")
    assert load_native_config(config_path) == original
    assert binding.read_bytes() == pinned
    assert load_desktop_session(sibling_path) == sibling
    assert load_native_config(sibling_config) == sibling_saved


def test_cli_replace_can_switch_accounts_after_full_legacy_revocation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise terminal replacement with the visible but unpinned session left by native revocation."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    path = desktop_session_path(paths)
    binding = path.with_name("legacy_account_key.json")
    save_desktop_session(path, SAVED_SESSION)
    config = save_native_config(
        native_config_path(tmp_path),
        replace(_run_config(roots=(tmp_path,), shell_enabled=True), revision=0),
        expected_revision=0,
    )
    old_key = desktop_account_key(SAVED_SESSION.homeserver, SAVED_SESSION.user_id)
    host = NativeDesktopHost(paths, helper_version="1")
    assert json.loads(binding.read_text()) == old_key
    [controller] = config.controllers
    asyncio.run(
        host.handle(
            NativeRequest(
                "revoke",
                "remove_controller",
                {
                    "account_key": old_key,
                    "expected_revision": config.revision,
                    "controller_key": controller_journal_key(controller.controller),
                },
            ),
        ),
    )
    assert load_desktop_session(path) == SAVED_SESSION
    before = cast("dict[str, Any]", host.status()["accounts"])
    assert before[old_key]["config"]["controllers"] == []
    assert not binding.exists()
    empty = load_native_config(native_config_path(tmp_path))
    assert not empty.controllers
    assert not empty.has_local_capability

    next_user = "@other:example.org"
    _stub_replacement_sso(monkeypatch, next_user)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    result = runner.invoke(desktop_app, ["login", "--replace", "--homeserver", SAVED_SESSION.homeserver])

    assert result.exit_code == 0, result.output
    assert load_desktop_session(path).user_id == next_user
    new_key = desktop_account_key(SAVED_SESSION.homeserver, next_user)
    assert not binding.exists()
    after = cast("dict[str, Any]", host.status()["accounts"])
    assert after.keys() == {new_key}
    assert after[new_key]["pairing"]["session_state"] == "ready"
    assert after[new_key]["pairing"]["user_id"] == next_user
    assert load_native_config(native_config_path(tmp_path)) == empty


def test_cli_bare_login_can_be_replaced_without_revocation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Signing in without saved controllers must not pin the legacy root."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    args = ["login", "--homeserver", SAVED_SESSION.homeserver]
    path = desktop_session_path(paths)
    binding = path.with_name("legacy_account_key.json")
    _stub_replacement_sso(monkeypatch, SAVED_SESSION.user_id)
    first = runner.invoke(desktop_app, args)
    assert first.exit_code == 0, first.output
    assert load_desktop_session(path).user_id == SAVED_SESSION.user_id
    assert not binding.exists()

    next_user = "@other:example.org"
    _stub_replacement_sso(monkeypatch, next_user)
    replaced = runner.invoke(desktop_app, [*args, "--replace"])
    assert replaced.exit_code == 0, replaced.output
    assert load_desktop_session(path).user_id == next_user
    assert not binding.exists()


@pytest.mark.parametrize("bound", [False, True], ids=["named-collision", "legacy-binding"])
def test_cli_run_refuses_root_session_relabeling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    bound: bool,
) -> None:
    """CLI run must not load legacy allowlists with a replaced session nor shadow a named slot."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    monkeypatch.setattr("mindroom.logging_config.setup_logging", lambda **_kwargs: None)
    bridge = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)
    session_path = desktop_session_path(paths)
    config = replace(_run_config(roots=(tmp_path,), shell_enabled=True), revision=0)
    save_native_config(native_config_path(tmp_path), config, expected_revision=0)
    save_desktop_session(session_path, SAVED_SESSION)
    if bound:
        NativeDesktopHost(paths, helper_version="1")
    replacement = replace(SAVED_SESSION, user_id="@other:example.org")
    if not bound:
        key = desktop_account_key(replacement.homeserver, replacement.user_id)
        named = tmp_path / "desktop_bridge" / "accounts" / key
        save_native_config(native_config_path(named), config, expected_revision=0)
    save_desktop_session(session_path, replacement)

    result = runner.invoke(desktop_app, ["run"])

    assert result.exit_code == 1
    assert ("bound to another account" if bound else "matches a separate desktop account") in result.output
    assert load_desktop_session(session_path) == replacement
    bridge.assert_not_awaited()


@pytest.mark.parametrize("phase", ["key-upload", "session-save"])
def test_failed_first_cli_login_does_not_bind_the_legacy_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    phase: str,
) -> None:
    """Only a saved login may bind an empty root; a retry can select a different account."""
    paths = replace(make_runtime_paths(tmp_path), storage_root=tmp_path)
    monkeypatch.setattr(desktop_cli, "activate_cli_runtime", lambda *_args, **_kwargs: paths)
    discover = AsyncMock(return_value=DesktopLoginMethod.SSO)
    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", discover)
    monkeypatch.setattr("mindroom.desktop.sso.receive_sso_login_token", lambda *_args, **_kwargs: "fixture-sso")
    next_user = "@other:example.org"
    mock_login = AsyncMock(
        side_effect=[
            nio.LoginResponse(SAVED_SESSION.user_id, "FIRST", "fixture-first"),
            nio.LoginResponse(next_user, "SECOND", "fixture-second"),
        ],
    )
    monkeypatch.setattr(nio.AsyncClient, "login", mock_login)
    path = desktop_session_path(paths)
    binding = path.with_name("legacy_account_key.json")
    owner = SimpleNamespace(client=object(), close=AsyncMock())
    monkeypatch.setattr("mindroom.desktop.session._open_owned_session", AsyncMock(return_value=owner))
    failure = DesktopSessionError("fixture first login failed")
    prepare = AsyncMock(side_effect=[failure if phase == "key-upload" else None, None])
    monkeypatch.setattr("mindroom.desktop.session.prepare_desktop_client", prepare)
    monkeypatch.setattr("mindroom.desktop.session.client_ed25519_fingerprint", lambda _client: "fixture-fingerprint")
    calls = 0

    def save(path: Path, session: DesktopMatrixSession) -> None:
        nonlocal calls
        calls += 1
        assert not binding.exists()
        if calls == 1 and phase == "session-save":
            raise failure
        save_desktop_session(path, session)

    monkeypatch.setattr("mindroom.desktop.session.save_desktop_session", save)
    args = ["login", "--homeserver", SAVED_SESSION.homeserver]

    failed = runner.invoke(desktop_app, args)
    assert failed.exit_code == 1
    assert str(failure) in failed.output
    assert not path.exists()
    assert not binding.exists()

    retried = runner.invoke(desktop_app, args)
    assert retried.exit_code == 0, retried.output
    assert load_desktop_session(path).user_id == next_user
    assert not binding.exists()
    assert owner.close.await_count == 2
