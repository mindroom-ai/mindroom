"""Saved desktop configuration, setup and access policy."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from mindroom.cli import desktop as desktop_cli
from mindroom.constants import RuntimePaths
from mindroom.desktop import native_config
from mindroom.desktop.account_key import desktop_account_key
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeControllerEntry,
    NativeDesktopConfig,
    NativeFilesConfig,
    NativeShellConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host import _NativeDesktopHost
from mindroom.desktop.session import DesktopMatrixSession, load_desktop_session, save_desktop_session
from mindroom.matrix.device_identity import PinnedMatrixDevice

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def shared_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Keep real saved state and replace only network/platform effects."""
    paths = SimpleNamespace(storage_root=tmp_path, env_value=lambda *_: None)
    save_desktop_session(
        tmp_path / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://example.org", "@person:example.org", "LOCAL", "private-token"),
    )
    monkeypatch.setattr(desktop_cli, "_activate_desktop_runtime", lambda *_args, **_kwargs: paths)
    monkeypatch.setattr(desktop_cli, "_ensure_desktop_dependencies", lambda *_: None)
    monkeypatch.setattr("mindroom.logging_config.setup_logging", lambda **_: None)
    return paths


@pytest.fixture
def run_bridge(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Replace the bridge run so `desktop run` returns after resolving its settings."""
    bridge = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_run_bridge", bridge)
    return bridge


def _config() -> NativeDesktopConfig:
    return NativeDesktopConfig(
        revision=0,
        enabled=True,
        controllers=(
            NativeControllerEntry(
                PinnedMatrixDevice("@controller:example.org", "CLOUD", "fingerprint"),
                ("@person:example.org",),
                ("mind",),
            ),
        ),
        allowed_app_ids=("com.apple.TextEdit",),
        capture=NativeCaptureConfig(max_screenshot_width=1200, jpeg_quality=75),
        browser=NativeBrowserConfig(),
    )


def _setup_args() -> list[str]:
    return [
        "setup",
        "--homeserver",
        "https://example.org",
        "--code",
        "short-lived-code",
        "--controller-user-id",
        "@controller:example.org",
        "--controller-device-id",
        "CLOUD",
        "--controller-ed25519",
        "fingerprint",
        "--allow-agent",
        "mind",
    ]


def test_cli_setup_stays_outside_native_account_storage(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal setup does not publish an account to the native host."""
    root = shared_setup.storage_root
    host = _NativeDesktopHost(RuntimePaths(root / "config.yaml", root, root / ".env", root), helper_version="test")
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="verification"))
    assert host.status()["accounts"] == {}

    result = CliRunner().invoke(desktop_cli.desktop_app, [*_setup_args(), "--allow-app", "com.apple.TextEdit"])

    assert result.exit_code == 0, result.output
    saved = load_native_config(native_config_path(shared_setup.storage_root))
    assert saved.allowed_agent_names == ("mind",)
    assert saved.allowed_requester_ids == ("@person:example.org",)
    assert saved.allowed_app_ids == ("com.apple.TextEdit",)
    assert host.status()["accounts"] == {}
    assert "short-lived-code" not in repr(saved.to_payload())
    assert "private-token" not in repr(host.status())


def test_setup_allows_the_chat_requester_when_the_bridge_uses_a_dedicated_account(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The requester who ran `!desktop setup` is allowed, not the bridge's own Matrix account."""
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="verification"))

    result = CliRunner().invoke(
        desktop_cli.desktop_app,
        [*_setup_args(), "--allow-requester", "@alice:example.org"],
    )

    assert result.exit_code == 0, result.output
    saved = load_native_config(native_config_path(shared_setup.storage_root))
    assert saved.allowed_requester_ids == ("@alice:example.org",)


def test_repairing_preserves_saved_app_choices(shared_setup: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairing the same controller again keeps the app's explicit local choices."""
    path = native_config_path(shared_setup.storage_root)
    previous = save_native_config(path, _config(), expected_revision=0)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="verification"))

    result = CliRunner().invoke(desktop_cli.desktop_app, _setup_args())

    assert result.exit_code == 0, result.output
    saved = load_native_config(path)
    assert saved.allowed_app_ids == previous.allowed_app_ids
    assert saved.capture == previous.capture
    assert saved.browser == previous.browser


@pytest.mark.parametrize("existing", [False, True])
def test_setup_from_an_older_server_resolves_agent_explicitly(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    existing: bool,
) -> None:
    """Older deployed commands omit agent flags; ask rather than guess from a saved controller."""
    path = native_config_path(shared_setup.storage_root)
    if existing:
        save_native_config(path, _config(), expected_revision=0)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="verification"))
    args = _setup_args()[:-2]

    result = CliRunner().invoke(desktop_cli.desktop_app, args, input="mind\n")

    assert result.exit_code == 0, result.output
    assert load_native_config(path).allowed_agent_names == ("mind",)
    assert "Agent name from the setup message" in result.output


def test_failed_pair_does_not_replace_saved_setup(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expired pairing code cannot replace existing app access."""
    path = native_config_path(shared_setup.storage_root)
    previous = save_native_config(path, _config(), expected_revision=0)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(side_effect=ValueError("expired code")))

    result = CliRunner().invoke(desktop_cli.desktop_app, [*_setup_args(), "--allow-app", "com.example.New"])

    assert result.exit_code == 1
    assert "expired code" in result.output
    assert load_native_config(path) == previous


@pytest.mark.parametrize("succeeds", [False, True])
def test_setup_remembers_cloudflare_access_after_a_successful_claim(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    succeeds: bool,
) -> None:
    """An older login upgraded through terminal setup also authenticates later app starts."""
    pair = AsyncMock(return_value="verification", side_effect=None if succeeds else ValueError("expired code"))
    monkeypatch.setattr(desktop_cli, "_pair_desktop", pair)
    monkeypatch.setattr("mindroom.desktop.session.desktop_http_headers", lambda *_args, **_kwargs: {})

    result = CliRunner().invoke(desktop_cli.desktop_app, [*_setup_args(), "--cloudflare-access"])

    assert result.exit_code == (0 if succeeds else 1), result.output
    session = load_desktop_session(shared_setup.storage_root / "desktop_bridge" / "matrix_session.json")
    assert session.cloudflare_access is succeeds


def test_setup_does_not_overwrite_a_login_replaced_during_pairing(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata persistence cannot resurrect the old device after another interface logs in."""
    path = shared_setup.storage_root / "desktop_bridge" / "matrix_session.json"
    replacement = DesktopMatrixSession("https://example.org", "@person:example.org", "NEW", "new-token")

    async def replace_login(**_: object) -> str:
        save_desktop_session(path, replacement)
        return "verification"

    monkeypatch.setattr(desktop_cli, "_pair_desktop", replace_login)
    monkeypatch.setattr("mindroom.desktop.session.desktop_http_headers", lambda *_args, **_kwargs: {})

    result = CliRunner().invoke(desktop_cli.desktop_app, [*_setup_args(), "--cloudflare-access"])

    assert result.exit_code == 1
    assert load_desktop_session(path) == replacement
    assert not native_config_path(shared_setup.storage_root).exists()


def test_cli_run_uses_app_settings_and_remains_observe_only(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
) -> None:
    """An app-configured bridge runs with no repeated controller or application flags."""
    path = native_config_path(shared_setup.storage_root)
    saved = save_native_config(path, _config(), expected_revision=0)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["run"])

    assert result.exit_code == 0, result.output
    args = run_bridge.await_args.kwargs
    assert args["config"] == saved
    assert args["allow_control"] is False
    assert args["shell_auto_approve_minutes"] is None
    assert load_native_config(path) == saved


def test_cli_run_does_not_mix_different_controller_with_saved_authority(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
) -> None:
    """A partial pin override never inherits a different controller's local authorization."""
    save_native_config(native_config_path(shared_setup.storage_root), _config(), expected_revision=0)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["run", "--controller-device-id", "OTHER"])

    assert result.exit_code != 0
    assert "controller" in result.output.lower()
    run_bridge.assert_not_called()


@pytest.mark.parametrize("state", ["missing", "disabled", "malformed"])
def test_cli_run_reports_unusable_saved_setup(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
    state: str,
) -> None:
    """Expected saved-configuration failures stay in the CLI error boundary."""
    path = native_config_path(shared_setup.storage_root)
    if state != "missing":
        save_native_config(path, replace(_config(), enabled=False), expected_revision=0)
    if state == "malformed":
        path.write_text("not JSON")

    result = CliRunner().invoke(desktop_cli.desktop_app, ["run"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Desktop bridge failed:" in result.output
    run_bridge.assert_not_called()


def test_setup_reports_a_concurrent_app_save_without_overwriting_it(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app edit during pairing remains saved and gives the terminal a readable conflict."""
    path = native_config_path(shared_setup.storage_root)
    previous = save_native_config(path, _config(), expected_revision=0)

    async def save_app_choices(**_: object) -> str:
        save_native_config(path, replace(previous, allowed_app_ids=()), expected_revision=previous.revision)
        return "verification"

    monkeypatch.setattr(desktop_cli, "_pair_desktop", save_app_choices)

    result = CliRunner().invoke(desktop_cli.desktop_app, _setup_args())

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Desktop setup failed:" in result.output
    assert load_native_config(path).allowed_app_ids == ()


def test_cli_run_keeps_relative_browser_path_support(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    run_bridge: AsyncMock,
) -> None:
    """Explicit CLI paths resolve before entering the app's absolute-path configuration schema."""
    root = shared_setup.storage_root
    (root / "browser").touch()
    monkeypatch.chdir(root)
    save_native_config(native_config_path(root), _config(), expected_revision=0)

    result = CliRunner().invoke(
        desktop_cli.desktop_app,
        ["run", "--browser-extension", "--browser-executable", "browser", "--browser-user-data-dir", "."],
    )

    assert result.exit_code == 0, result.output
    browser = run_bridge.await_args.kwargs["config"].browser
    assert browser.enabled is True
    assert browser.executable_path == (root / "browser").resolve()
    assert browser.profile_dir is None
    assert "--browser-user-data-dir is deprecated and ignored" in result.output
    assert "--browser-user-data-dir" not in CliRunner().invoke(desktop_cli.desktop_app, ["run", "--help"]).output


def test_idle_host_refreshes_external_changes_and_removal(tmp_path: Path) -> None:
    """Polling follows the account file instead of retaining a stale allowlist."""
    key = desktop_account_key("https://example.org", "@person:example.org")
    path = native_config_path(tmp_path / "accounts" / key)
    first = save_native_config(path, _config(), expected_revision=0)
    paths = RuntimePaths(tmp_path / "config.yaml", tmp_path, tmp_path / ".env", tmp_path)
    host = _NativeDesktopHost(paths, helper_version="test")
    save_native_config(path, replace(first, allowed_app_ids=("com.example.New",)), expected_revision=first.revision)
    assert host.status()["accounts"][key]["config"]["allowed_app_ids"] == ["com.example.New"]
    path.unlink()
    assert host.status()["accounts"][key]["config"]["state"] == "missing"


@pytest.mark.parametrize("command", ["setup", "run"])
def test_invalid_controller_has_a_cli_error_before_network_activity(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    run_bridge: AsyncMock,
    command: str,
) -> None:
    """Malformed pasted identities fail clearly instead of escaping as a traceback."""
    pair = AsyncMock()
    monkeypatch.setattr(desktop_cli, "_pair_desktop", pair)
    args = _setup_args()
    args[args.index("--controller-user-id") + 1] = "invalid-controller"
    if command == "run":
        args = ["run", *args[5:]]
    result = CliRunner().invoke(desktop_cli.desktop_app, args)
    assert result.exit_code == 1
    assert "@user:server" in result.output
    assert not native_config_path(shared_setup.storage_root).exists()
    pair.assert_not_called()
    run_bridge.assert_not_called()


def _shown(output: str) -> str:
    """Join terminal lines so assertions do not depend on the console's wrapping width."""
    return " ".join(output.split())


def _folder(shared_setup: SimpleNamespace, name: str = "selected") -> Path:
    folder = shared_setup.storage_root / name
    folder.mkdir()
    return folder.resolve()


def _with_local_access(config: NativeDesktopConfig, root: Path) -> NativeDesktopConfig:
    return replace(config, files=NativeFilesConfig((root,)), shell=NativeShellConfig(enabled=True))


def test_access_saves_folders_and_shell_for_the_native_loader_and_run(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
) -> None:
    """Terminal access edits reach the next run, and leave every other setting alone."""
    path = native_config_path(shared_setup.storage_root)
    previous = save_native_config(path, _config(), expected_revision=0)
    folder = _folder(shared_setup)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", "--allow-folder", str(folder), "--shell"])

    assert result.exit_code == 0, result.output
    saved = load_native_config(path)
    assert saved.files.roots == (folder,)
    assert saved.shell.enabled is True
    assert saved.revision == previous.revision + 1
    assert replace(saved, files=previous.files, shell=previous.shell, revision=previous.revision) == previous
    assert "Read-only folders:" in _shown(result.output)
    assert str(folder) in _shown(result.output)
    assert "Shell command requests: enabled" in _shown(result.output)
    assert "full access" in _shown(result.output)

    run = CliRunner().invoke(desktop_cli.desktop_app, ["run"])

    assert run.exit_code == 0, run.output
    kwargs = run_bridge.await_args.kwargs
    assert kwargs["config"] == saved
    assert kwargs["shell_auto_approve_minutes"] is None
    assert load_native_config(path) == saved


def test_access_changes_only_the_named_setting(shared_setup: SimpleNamespace) -> None:
    """Omitted options keep saved values, and a bare access command only reports them."""
    path = native_config_path(shared_setup.storage_root)
    first, second = _folder(shared_setup, "first"), _folder(shared_setup, "second")
    saved = save_native_config(path, _with_local_access(_config(), first), expected_revision=0)
    runner = CliRunner()

    report = runner.invoke(desktop_cli.desktop_app, ["access"])
    assert report.exit_code == 0, report.output
    assert load_native_config(path) == saved
    assert str(first) in _shown(report.output)
    assert "Shell command requests: enabled" in _shown(report.output)

    assert runner.invoke(desktop_cli.desktop_app, ["access", "--no-shell"]).exit_code == 0
    assert load_native_config(path).files.roots == (first,)
    assert load_native_config(path).shell.enabled is False

    assert runner.invoke(desktop_cli.desktop_app, ["access", "--allow-folder", str(second)]).exit_code == 0
    assert load_native_config(path).files.roots == (first, second)

    assert runner.invoke(desktop_cli.desktop_app, ["access", "--allow-folder", str(first)]).exit_code == 0
    assert load_native_config(path).files.roots == (first, second)

    cleared = runner.invoke(desktop_cli.desktop_app, ["access", "--clear-folders"])
    assert cleared.exit_code == 0, cleared.output
    assert load_native_config(path).files.roots == ()
    assert load_native_config(path).shell.enabled is False
    assert "Read-only folders: none" in _shown(cleared.output)


@pytest.mark.parametrize(
    ("arguments", "exit_code", "message"),
    [
        (["--clear-folders", "--allow-folder", "{folder}"], 2, "cannot be combined"),
        (["--allow-folder", "{missing}"], 1, "not an existing directory"),
    ],
)
def test_access_rejects_conflicting_or_missing_folders_without_saving(
    shared_setup: SimpleNamespace,
    arguments: list[str],
    exit_code: int,
    message: str,
) -> None:
    """Contradictory or unusable folder edits leave the saved setup untouched."""
    path = native_config_path(shared_setup.storage_root)
    saved = save_native_config(path, _config(), expected_revision=0)
    values = {"folder": str(_folder(shared_setup)), "missing": str(shared_setup.storage_root / "missing")}

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", *(item.format(**values) for item in arguments)])

    assert result.exit_code == exit_code
    assert message in _shown(result.output)
    assert load_native_config(path) == saved


@pytest.mark.parametrize(("folder", "shell"), [(True, False), (False, True)])
def test_access_without_posix_never_saves_folders_or_shell(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    folder: bool,
    shell: bool,
) -> None:
    """Windows cannot run folders or shell, so access refuses them instead of saving a setup the run rejects."""
    path = native_config_path(shared_setup.storage_root)
    saved = save_native_config(path, _config(), expected_revision=0)
    monkeypatch.setattr(native_config, "_LOCAL_ACCESS_SUPPORTED", False)
    arguments = ["--allow-folder", str(_folder(shared_setup))] if folder else []

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", *arguments, *(["--shell"] if shell else [])])

    assert result.exit_code == 1
    assert "need macOS or Linux" in _shown(result.output)
    assert "`mindroom desktop access --clear-folders --no-shell`" in _shown(result.output)
    assert "full access" not in _shown(result.output)
    assert load_native_config(path) == saved


def test_access_without_posix_still_turns_folders_and_shell_off(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command the refusal names clears setup saved elsewhere."""
    path = native_config_path(shared_setup.storage_root)
    local_access = _with_local_access(_config(), _folder(shared_setup))
    save_native_config(path, local_access, expected_revision=0)
    monkeypatch.setattr(native_config, "_LOCAL_ACCESS_SUPPORTED", False)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", "--clear-folders", "--no-shell"])

    assert result.exit_code == 0, result.output
    cleared = load_native_config(path)
    assert (cleared.files.roots, cleared.shell.enabled) == ((), False)


@pytest.mark.parametrize("state", ["missing", "disabled"])
def test_access_requires_saved_enabled_setup(shared_setup: SimpleNamespace, state: str) -> None:
    """Local access is attached to an existing pairing and never creates a configuration."""
    path = native_config_path(shared_setup.storage_root)
    if state == "disabled":
        save_native_config(path, replace(_config(), enabled=False), expected_revision=0)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", "--shell"])

    assert result.exit_code == 1
    assert "Desktop access update failed:" in _shown(result.output)
    if state == "missing":
        assert not path.exists()
    else:
        assert load_native_config(path).shell.enabled is False


def test_access_edit_loses_to_a_concurrent_app_save(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The terminal edit uses compare-and-swap, so an app save in between is never overwritten."""
    path = native_config_path(shared_setup.storage_root)
    save_native_config(path, _config(), expected_revision=0)
    real_load = native_config.load_native_config
    loads = 0

    def load_then_app_saves(config_path: Path) -> NativeDesktopConfig:
        nonlocal loads
        loaded = real_load(config_path)
        loads += 1
        if loads == 1:
            save_native_config(config_path, replace(loaded, allowed_app_ids=()), expected_revision=loaded.revision)
        return loaded

    monkeypatch.setattr(native_config, "load_native_config", load_then_app_saves)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["access", "--shell"])

    assert result.exit_code == 1
    assert "changed; reload it and try again" in _shown(result.output)
    saved = real_load(path)
    assert saved.allowed_app_ids == ()
    assert saved.shell.enabled is False


def test_setup_preserves_folder_shell_and_apps_when_repairing_or_rotating_controller(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-pairing or rotating a controller via CLI setup preserves saved apps, folders, and shell access."""
    path = native_config_path(shared_setup.storage_root)
    folder = _folder(shared_setup)
    initial = _with_local_access(_config(), folder)
    save_native_config(path, initial, expected_revision=0)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="verification"))

    same = CliRunner().invoke(desktop_cli.desktop_app, _setup_args())

    assert same.exit_code == 0, same.output
    assert load_native_config(path).files.roots == (folder,)
    assert load_native_config(path).shell.enabled is True
    args = _setup_args()
    args[args.index("--controller-device-id") + 1] = "OTHER"

    other = CliRunner().invoke(desktop_cli.desktop_app, args)

    assert other.exit_code == 0, other.output
    saved = load_native_config(path)
    assert [entry.controller.device_id for entry in saved.controllers] == ["OTHER"]
    assert saved.files.roots == (folder,)
    assert saved.shell.enabled is True
    assert saved.allowed_app_ids == initial.allowed_app_ids

    different_user_args = _setup_args()
    different_user_args[different_user_args.index("--controller-user-id") + 1] = "@other-agent:example.org"
    different_user_args[different_user_args.index("--controller-device-id") + 1] = "OTHER_AGENT"
    switched = CliRunner().invoke(desktop_cli.desktop_app, different_user_args)
    assert switched.exit_code == 0, switched.output
    after_switch = load_native_config(path)
    assert [entry.controller.user_id for entry in after_switch.controllers] == ["@other-agent:example.org"]
    assert after_switch.files.roots == ()
    assert after_switch.shell.enabled is False
    assert after_switch.allowed_app_ids == ()


def test_folder_and_shell_run_skips_gui_dependencies(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    run_bridge: AsyncMock,
) -> None:
    """A run without applications starts without installing or importing the GUI runtime."""
    folder = _folder(shared_setup)
    config = _with_local_access(replace(_config(), allowed_app_ids=()), folder)
    save_native_config(native_config_path(shared_setup.storage_root), config, expected_revision=0)

    def forbidden_dependencies(*_args: object) -> None:
        pytest.fail("GUI dependencies installed for a run without applications")

    monkeypatch.setattr(desktop_cli, "_ensure_desktop_dependencies", forbidden_dependencies)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["run", "--shell-auto-approve-minutes", "5"])

    assert result.exit_code == 0, result.output
    kwargs = run_bridge.await_args.kwargs
    assert kwargs["config"].allowed_app_ids == ()
    assert kwargs["config"].files.roots == (folder,)
    assert kwargs["config"].shell.enabled is True
    assert kwargs["shell_auto_approve_minutes"] == 5


@pytest.mark.parametrize(("minutes", "exit_code"), [("5", 1), ("0", 2), ("61", 2)])
def test_shell_auto_approval_flag_needs_saved_shell_access_and_a_bounded_duration(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
    minutes: str,
    exit_code: int,
) -> None:
    """The transient grant is refused without saved shell access and outside 1 to 60 minutes."""
    save_native_config(native_config_path(shared_setup.storage_root), _config(), expected_revision=0)

    result = CliRunner().invoke(desktop_cli.desktop_app, ["run", "--shell-auto-approve-minutes", minutes])

    assert result.exit_code == exit_code
    if exit_code == 1:
        assert "mindroom desktop access --shell" in _shown(result.output)
    run_bridge.assert_not_called()


def test_cli_run_with_explicit_controller_pin_narrows_and_unpinned_announces_all(
    shared_setup: SimpleNamespace,
    run_bridge: AsyncMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit --controller-* flags narrow the run to only that controller; unpinned runs display all controllers."""
    ctrl_a = PinnedMatrixDevice("@controller:example.org", "CLOUD_A", "fp-a")
    ctrl_b = PinnedMatrixDevice("@controller2:example.org", "CLOUD_B", "fp-b")
    two_ctrl = NativeDesktopConfig(
        revision=0,
        enabled=True,
        controllers=(
            NativeControllerEntry(ctrl_a, ("@alice:example.org",), ("agent_a",)),
            NativeControllerEntry(ctrl_b, ("@bob:example.org",), ("agent_b",)),
        ),
        allowed_app_ids=("com.apple.TextEdit",),
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(),
        shell=NativeShellConfig(enabled=True),
    )
    save_native_config(native_config_path(shared_setup.storage_root), two_ctrl, expected_revision=0)

    pinned = CliRunner().invoke(
        desktop_cli.desktop_app,
        [
            "run",
            "--controller-user-id",
            ctrl_b.user_id,
            "--controller-device-id",
            ctrl_b.device_id,
            "--controller-ed25519",
            ctrl_b.ed25519,
            "--allow-agent",
            "custom_b",
            "--allow-control",
            "--shell-auto-approve-minutes",
            "5",
        ],
    )
    assert pinned.exit_code == 0, pinned.output
    pinned_cfg = run_bridge.await_args.kwargs["config"]
    assert [entry.controller for entry in pinned_cfg.controllers] == [ctrl_b]
    assert pinned_cfg.controllers[0].allowed_agent_names == ("custom_b",)
    assert pinned_cfg.controllers[0].allowed_requester_ids == ("@bob:example.org",)
    assert run_bridge.await_args.kwargs["allow_control"] is True
    assert run_bridge.await_args.kwargs["shell_auto_approve_minutes"] == 5

    unpinned = CliRunner().invoke(desktop_cli.desktop_app, ["run"])
    assert unpinned.exit_code == 0, unpinned.output
    unpinned_cfg = run_bridge.await_args.kwargs["config"]
    assert [entry.controller for entry in unpinned_cfg.controllers] == [ctrl_a, ctrl_b]

    desktop_cli._announce_bridge(
        unpinned_cfg,
        allow_control=False,
        lease_minutes=15,
        shell_auto_approve_minutes=None,
    )
    announced = capsys.readouterr().out
    assert ctrl_a.user_id in announced
    assert ctrl_a.device_id in announced
    assert ctrl_b.user_id in announced
    assert ctrl_b.device_id in announced


def test_cli_setup_handles_empty_controllers_and_preserves_unrelated_controllers(
    shared_setup: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desktop setup handles empty previous.controllers and preserves unrelated controllers on update/rotation."""
    path = native_config_path(shared_setup.storage_root)
    monkeypatch.setattr(desktop_cli, "_pair_desktop", AsyncMock(return_value="VERIFY-99"))

    # Empty v2 config (0 controllers, disabled) must be treated as fresh setup without crashing.
    empty_v2 = NativeDesktopConfig(
        revision=0,
        enabled=False,
        controllers=(),
        allowed_app_ids=(),
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(),
    )
    save_native_config(path, empty_v2, expected_revision=0)

    first = CliRunner().invoke(desktop_cli.desktop_app, [*_setup_args(), "--allow-app", "com.apple.TextEdit"])
    assert first.exit_code == 0, first.output
    assert "!desktop confirm short-lived-code VERIFY-99" in first.output
    saved_first = load_native_config(path)
    assert saved_first.revision == 2
    assert len(saved_first.controllers) == 1

    # Add a second unrelated controller B, then re-pair A -> B must be preserved!
    ctrl_b = PinnedMatrixDevice("@controller2:example.org", "CLOUD_B", "fp-b")
    with_b = saved_first.with_upserted_controller(
        NativeControllerEntry(ctrl_b, ("@bob:example.org",), ("helper",)),
    )
    save_native_config(path, with_b, expected_revision=saved_first.revision)

    repair_a = CliRunner().invoke(desktop_cli.desktop_app, _setup_args())
    assert repair_a.exit_code == 0, repair_a.output
    after_repair = load_native_config(path)
    assert [e.controller.device_id for e in after_repair.controllers] == ["CLOUD", "CLOUD_B"]
    assert after_repair.allowed_app_ids == ("com.apple.TextEdit",)

    # Rotate A's device ID -> replaces A with A_ROTATED while preserving unrelated B!
    rotate_args = _setup_args()
    rotate_args[rotate_args.index("--controller-device-id") + 1] = "CLOUD_ROTATED"
    rotated = CliRunner().invoke(desktop_cli.desktop_app, rotate_args)
    assert rotated.exit_code == 0, rotated.output
    after_rotate = load_native_config(path)
    assert [e.controller.device_id for e in after_rotate.controllers] == ["CLOUD_ROTATED", "CLOUD_B"]
