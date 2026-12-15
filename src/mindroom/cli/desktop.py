"""CLI for the lightweight Matrix-attached desktop bridge."""

# NativeConfigError takes a stable wire code before its user-facing message.
# ruff: noqa: EM101

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console

from mindroom import constants
from mindroom.cli.config import activate_cli_runtime, print_literal
from mindroom.cli.help_format import PanelOrderedGroup
from mindroom.desktop.command_journal import (
    DesktopCommandJournalError,
    check_controller_binding,
    controller_journal_key,
    retire_offline_controller,
)
from mindroom.desktop.login_method import DesktopLoginMethod
from mindroom.desktop.native_config import MAX_JPEG_QUALITY, MIN_JPEG_QUALITY
from mindroom.desktop.native_messaging_framing import MINDROOM_CHROME_WEB_STORE_URL
from mindroom.desktop.protocol import DesktopProtocolError, desktop_metadata_text

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.bridge_session import DesktopBridgeSessionDeps
    from mindroom.desktop.native_config import NativeControllerEntry, NativeDesktopConfig
    from mindroom.desktop.session import DesktopMatrixSession

_console = Console()
_error_console = Console(stderr=True)
_DESKTOP_EXTRA = "desktop"
_DESKTOP_DEPENDENCIES = ["pillow"]
_MACOS_DESKTOP_DEPENDENCIES = [
    "pyobjc-framework-applicationservices",
    "pyobjc-framework-cocoa",
    "pyobjc-framework-quartz",
    "pyobjc-framework-screencapturekit",
]

_SETUP_MISSING = (
    "For GUI setup in MindRoom Chat for Mac on Apple silicon, choose Give Mac Access or send `/desktop` in the "
    "agent's room. For CLI setup, run the `mindroom desktop setup` command shown in your agent chat."
)
_SETUP_DISABLED = (
    "Desktop access is disabled in the saved configuration. Rerun `mindroom desktop setup` for CLI use, "
    "or choose Give Mac Access or send `/desktop` in the agent's room in MindRoom Chat for Mac on Apple silicon."
)
_SHELL_WARNING = (
    "Warning: shell commands run as your user account with its full access, including files outside the "
    "selected folders, the network, and anything your login shell profile exports. Selected folders and the "
    "working directory do not confine them. Each command still needs your approval on this computer."
)

desktop_app = typer.Typer(
    cls=PanelOrderedGroup,
    name="desktop",
    help=(
        "Share local apps, folders, and shell commands with cloud MindRoom.\n\n"
        "Agents reach only allowlisted apps, read-only folders, and shell commands approved here, over Matrix E2EE."
    ),
    no_args_is_help=True,
)

_USER_ID_OPTION: str | None = typer.Option(
    None,
    "--user-id",
    help="Expected Matrix user ID; required for password login and optional for SSO.",
    rich_help_panel="Matrix connection",
)

_HOMESERVER_OPTION: str | None = typer.Option(
    None,
    "--homeserver",
    help="Matrix homeserver URL; defaults to the configured MindRoom homeserver.",
    rich_help_panel="Matrix connection",
)

_CLOUDFLARE_ACCESS_OPTION: bool = typer.Option(
    False,
    "--cloudflare-access",
    envvar="MINDROOM_DESKTOP_CLOUDFLARE_ACCESS",
    help="Authenticate Matrix requests interactively with the local cloudflared CLI.",
    rich_help_panel="Matrix connection",
)

_MATRIX_HTTP_HEADERS_FILE_OPTION: Path | None = typer.Option(
    None,
    "--matrix-http-headers-file",
    envvar="MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_FILE",
    help="Owner-only JSON file of HTTP headers added to every Matrix request.",
    rich_help_panel="Matrix connection",
)

_CONFIG_PATH_OPTION: Path | None = typer.Option(
    None,
    "--config",
    "-c",
    help="MindRoom config path used for runtime env.",
)

_STORAGE_PATH_OPTION: Path | None = typer.Option(
    None,
    "--storage-path",
    "-s",
    help="Desktop bridge state directory.",
)

_CODE_OPTION: str = typer.Option(
    ...,
    "--code",
    help="Short-lived code returned by /desktop setup.",
    rich_help_panel="Pairing",
)

_CONTROLLER_USER_ID_OPTION: str = typer.Option(
    ...,
    "--controller-user-id",
    help="Pinned cloud controller Matrix user.",
    rich_help_panel="Pairing",
)

_CONTROLLER_DEVICE_ID_OPTION: str = typer.Option(
    ...,
    "--controller-device-id",
    help="Pinned cloud controller device.",
    rich_help_panel="Pairing",
)

_CONTROLLER_ED25519_OPTION: str = typer.Option(
    ...,
    "--controller-ed25519",
    help="Pinned controller fingerprint.",
    rich_help_panel="Pairing",
)


@desktop_app.command("app", rich_help_panel="Advanced")
def desktop_native_app(
    config_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--config",
        help="Path to local MindRoom configuration.",
    ),
    storage_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--storage-path",
        help="Path to local MindRoom storage.",
    ),
) -> None:
    """Serve the macOS app's private helper over standard input and output."""
    from mindroom import __version__  # noqa: PLC0415
    from mindroom.desktop.native_host import run_native_stdio  # noqa: PLC0415

    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    asyncio.run(run_native_stdio(runtime_paths, helper_version=__version__))


def _activate_desktop_runtime(config_path: Path | None, *, storage_path: Path | None) -> RuntimePaths:
    """Resolve local Desktop state without making it depend on the working directory."""
    process_env = constants.exported_process_env()
    has_explicit_config = any(
        value is not None and str(value).strip()
        for value in (
            config_path,
            process_env.get("MINDROOM_CONFIG_PATH"),
        )
    )
    if not has_explicit_config:
        config_path = Path.home() / ".mindroom" / "config.yaml"
    return activate_cli_runtime(config_path, storage_path=storage_path)


def _ensure_desktop_dependencies(runtime_paths: RuntimePaths) -> None:
    """Install the optional desktop runtime before starting the bridge."""
    from mindroom.desktop.provider import DesktopProviderError  # noqa: PLC0415
    from mindroom.tool_system.dependencies import ensure_optional_deps  # noqa: PLC0415

    dependencies = [*_DESKTOP_DEPENDENCIES]
    if sys.platform == "darwin":
        dependencies.extend(_MACOS_DESKTOP_DEPENDENCIES)
    try:
        ensure_optional_deps(dependencies, _DESKTOP_EXTRA, runtime_paths)
    except ImportError as exc:
        raise DesktopProviderError(str(exc)) from exc


def _request_required_desktop_permissions() -> None:
    """Request required local permissions before connecting the Desktop bridge."""
    from mindroom.desktop.provider import (  # noqa: PLC0415
        DesktopProviderError,
        request_macos_desktop_permissions,
    )

    missing_permissions = request_macos_desktop_permissions()
    if not missing_permissions:
        return
    permission_names = " and ".join(missing_permissions)
    permission_label = "permission" if len(missing_permissions) == 1 else "permissions"
    msg = (
        f"macOS has not applied {permission_names} {permission_label} to the terminal app running this command. "
        "macOS applies a grant only after that app restarts, even if it is already listed and enabled in "
        "System Settings > Privacy & Security. Enable it there if needed, quit the terminal app completely "
        "(Cmd-Q; closing its windows is not enough), reopen it, then run `mindroom desktop run` again."
    )
    if os.environ.get("TMUX"):
        msg += (
            " This command runs inside tmux, whose existing server does not pick up the new grant: after reopening "
            "the terminal app, also run `tmux kill-server`, or start the bridge outside tmux."
        )
    raise DesktopProviderError(msg)


@desktop_app.command("login", rich_help_panel="Advanced")
def desktop_login(
    user_id: str | None = _USER_ID_OPTION,
    homeserver: str | None = _HOMESERVER_OPTION,
    login_method: DesktopLoginMethod = typer.Option(  # noqa: B008
        DesktopLoginMethod.AUTO,
        "--login-method",
        case_sensitive=False,
        help="Matrix login method. Auto uses browser SSO when advertised, otherwise password.",
    ),
    sso_idp: str | None = typer.Option(
        None,
        "--sso-idp",
        help="Matrix SSO identity-provider ID. Selects SSO when login method is auto.",
    ),
    open_browser: bool = typer.Option(
        True,
        "--open-browser/--no-open-browser",
        help="Open Matrix SSO in the default browser; otherwise print the URL.",
    ),
    cloudflare_access: bool = _CLOUDFLARE_ACCESS_OPTION,
    replace: bool = typer.Option(False, "--replace", help="Replace the saved session with a fresh Matrix device."),
    matrix_http_headers_file: Path | None = _MATRIX_HTTP_HEADERS_FILE_OPTION,
    config_path: Path | None = _CONFIG_PATH_OPTION,
    storage_path: Path | None = _STORAGE_PATH_OPTION,
) -> None:
    """Log in once, create an Olm device, and save its access token privately."""
    from mindroom.constants import runtime_matrix_homeserver  # noqa: PLC0415
    from mindroom.desktop.cloudflare_access import CloudflareAccessError  # noqa: PLC0415
    from mindroom.desktop.session import (  # noqa: PLC0415
        DesktopSessionError,
        desktop_http_headers,
        desktop_session_path,
        resolve_desktop_login_method,
    )
    from mindroom.desktop.sso import DesktopSsoError, receive_sso_login_token  # noqa: PLC0415

    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    session_path = desktop_session_path(runtime_paths)
    if session_path.exists() and not replace:
        print_literal(
            "[red]Error:[/red] ",
            f"Session already exists at {session_path}. Use --replace explicitly.",
            console=_error_console,
        )
        raise typer.Exit(1)
    try:
        resolved_homeserver = homeserver or runtime_matrix_homeserver(runtime_paths)
        http_headers = desktop_http_headers(
            resolved_homeserver,
            matrix_http_headers_file,
            cloudflare_access=cloudflare_access,
        )
        requested_login_method = _login_method_for_sso_idp(login_method, sso_idp=sso_idp)
        resolved_login_method = asyncio.run(
            resolve_desktop_login_method(
                requested_login_method,
                homeserver=resolved_homeserver,
                runtime_paths=runtime_paths,
                http_headers=http_headers,
            ),
        )
        password: str | None = None
        login_token: str | None = None
        if resolved_login_method is DesktopLoginMethod.PASSWORD:
            user_id = _require_password_user_id(user_id)
            password = os.environ.get("MINDROOM_DESKTOP_MATRIX_PASSWORD")
            if password is None:
                password = typer.prompt("Matrix password", hide_input=True, confirmation_prompt=False)
        else:
            login_token = receive_sso_login_token(
                resolved_homeserver,
                open_browser=open_browser,
                announce=lambda message: print_literal("", message, console=_console),
                idp_id=sso_idp,
            )
        asyncio.run(
            _login_and_save(
                runtime_paths=runtime_paths,
                homeserver=resolved_homeserver,
                user_id=user_id,
                password=password,
                login_token=login_token,
                session_path=session_path,
                http_headers=http_headers,
                cloudflare_access=cloudflare_access,
            ),
        )
    except (CloudflareAccessError, DesktopSessionError, DesktopSsoError) as exc:
        print_literal("[red]Desktop login failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None


def _require_password_user_id(user_id: str | None) -> str:
    """Return a password-login identity or raise one friendly CLI error."""
    from mindroom.desktop.session import DesktopSessionError  # noqa: PLC0415

    if user_id is None:
        msg = "--user-id is required for Matrix password login."
        raise DesktopSessionError(msg)
    return user_id


def _login_method_for_sso_idp(
    login_method: DesktopLoginMethod,
    *,
    sso_idp: str | None,
) -> DesktopLoginMethod:
    """Make an explicit SSO provider select SSO without hiding conflicts."""
    if sso_idp is None:
        return login_method
    if login_method is DesktopLoginMethod.PASSWORD:
        from mindroom.desktop.session import DesktopSessionError  # noqa: PLC0415

        msg = "--sso-idp cannot be used with --login-method password."
        raise DesktopSessionError(msg)
    return DesktopLoginMethod.SSO


async def _login_and_save(
    *,
    runtime_paths: RuntimePaths,
    homeserver: str,
    user_id: str | None,
    password: str | None,
    login_token: str | None,
    session_path: Path,
    http_headers: Mapping[str, str] | None,
    cloudflare_access: bool,
) -> None:
    from mindroom.desktop.session import (  # noqa: PLC0415
        client_ed25519_fingerprint,
        login_desktop_client,
        save_desktop_session,
    )

    owner, session = await login_desktop_client(
        homeserver=homeserver,
        user_id=user_id,
        password=password,
        login_token=login_token,
        runtime_paths=runtime_paths,
        http_headers=http_headers,
        cloudflare_access=cloudflare_access,
    )
    try:
        save_desktop_session(session_path, session)
        fingerprint = client_ed25519_fingerprint(owner.client)
        _print_device_identity(session, fingerprint=fingerprint, session_path=session_path)
    finally:
        await owner.close()


def _print_device_identity(
    session: DesktopMatrixSession,
    *,
    fingerprint: str,
    session_path: Path,
) -> None:
    _console.print("[green]Desktop Matrix device ready.[/green]")
    print_literal("  Session: ", session_path, console=_console)
    print_literal("  User: ", session.user_id, console=_console)
    _console.print(f"  Device: {session.device_id}")
    _console.print(f"  Ed25519: {fingerprint}")
    _console.print("\nUse the pairing command returned by `/desktop setup` in the direct agent chat.")


def _claim_pairing(
    *,
    runtime_paths: RuntimePaths,
    code: str,
    label: str | None = None,
    controller_user_id: str,
    controller_device_id: str,
    controller_ed25519: str,
    cloudflare_access: bool,
    matrix_http_headers_file: Path | None,
) -> str:
    from mindroom.desktop.cloudflare_access import CloudflareAccessError  # noqa: PLC0415
    from mindroom.desktop.session import (  # noqa: PLC0415
        DesktopSessionError,
        desktop_http_headers,
        desktop_session_path,
        load_desktop_session,
    )
    from mindroom.matrix.olm_to_device import OlmToDeviceError  # noqa: PLC0415

    try:
        session = load_desktop_session(desktop_session_path(runtime_paths))
        http_headers = desktop_http_headers(
            session.homeserver,
            matrix_http_headers_file,
            cloudflare_access=cloudflare_access or session.cloudflare_access,
        )
        return asyncio.run(
            _pair_desktop(
                runtime_paths=runtime_paths,
                session=session,
                code=code,
                label=label,
                controller_user_id=controller_user_id,
                controller_device_id=controller_device_id,
                controller_ed25519=controller_ed25519,
                http_headers=http_headers,
            ),
        )
    except (CloudflareAccessError, DesktopSessionError, OlmToDeviceError, ValueError) as exc:
        print_literal("[red]Desktop pairing failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None


def _print_pairing_confirmation(code: str, verification: str) -> None:
    _console.print("[green]Pairing claim accepted.[/green] Return to the chat and run:")
    _console.print(f"!desktop confirm {code} {verification}", markup=False)


@desktop_app.command("pair", rich_help_panel="Advanced")
def desktop_pair(
    code: str = _CODE_OPTION,
    controller_user_id: str = _CONTROLLER_USER_ID_OPTION,
    controller_device_id: str = _CONTROLLER_DEVICE_ID_OPTION,
    controller_ed25519: str = _CONTROLLER_ED25519_OPTION,
    cloudflare_access: bool = _CLOUDFLARE_ACCESS_OPTION,
    matrix_http_headers_file: Path | None = _MATRIX_HTTP_HEADERS_FILE_OPTION,
    config_path: Path | None = _CONFIG_PATH_OPTION,
    storage_path: Path | None = _STORAGE_PATH_OPTION,
) -> str:
    """Claim one requester-agent pairing through authenticated Matrix E2EE."""
    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    verification = _claim_pairing(
        runtime_paths=runtime_paths,
        code=code,
        controller_user_id=controller_user_id,
        controller_device_id=controller_device_id,
        controller_ed25519=controller_ed25519,
        cloudflare_access=cloudflare_access,
        matrix_http_headers_file=matrix_http_headers_file,
    )
    _print_pairing_confirmation(code, verification)
    return verification


@desktop_app.command("setup", rich_help_panel="Set up and run")
def desktop_setup(
    code: str = _CODE_OPTION,
    label: str | None = typer.Option(None, "--label", help="Display name for this computer in the agent chat."),
    controller_user_id: str = _CONTROLLER_USER_ID_OPTION,
    controller_device_id: str = _CONTROLLER_DEVICE_ID_OPTION,
    controller_ed25519: str = _CONTROLLER_ED25519_OPTION,
    allow_requester: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-requester",
        help="Chat user from the setup message; defaults to the logged-in account. Repeat as needed.",
        rich_help_panel="Access",
    ),
    allow_agent: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-agent",
        help="Agent name from the setup message; prompts if omitted. Repeat as needed.",
        rich_help_panel="Access",
    ),
    allow_app: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-app",
        help=(
            "Save allowed app IDs for CLI runs. For GUI setup, use Give Mac Access or bare /desktop "
            "in MindRoom Chat for Mac on Apple silicon."
        ),
        rich_help_panel="Access",
    ),
    user_id: str | None = _USER_ID_OPTION,
    homeserver: str | None = _HOMESERVER_OPTION,
    cloudflare_access: bool = _CLOUDFLARE_ACCESS_OPTION,
    matrix_http_headers_file: Path | None = _MATRIX_HTTP_HEADERS_FILE_OPTION,
    config_path: Path | None = _CONFIG_PATH_OPTION,
    storage_path: Path | None = _STORAGE_PATH_OPTION,
) -> None:
    """Pair and save the desktop connection for CLI use."""
    from mindroom.constants import runtime_matrix_homeserver  # noqa: PLC0415
    from mindroom.desktop.native_config import (  # noqa: PLC0415
        NativeConfigError,
        NativeControllerEntry,
        NativeDesktopConfig,
        native_config_path,
        new_pairing_id,
        save_native_config,
    )
    from mindroom.desktop.native_host import desktop_host_lock  # noqa: PLC0415
    from mindroom.desktop.session import (  # noqa: PLC0415
        DesktopSessionError,
        desktop_session_path,
        load_desktop_session,
        save_desktop_session,
    )
    from mindroom.matrix.device_identity import PinnedMatrixDevice  # noqa: PLC0415

    try:
        label = desktop_metadata_text(label, "label")
    except DesktopProtocolError as exc:
        print_literal("[red]Desktop setup failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None
    if allow_agent is None:
        allow_agent = [typer.prompt("Agent name from the setup message").strip()]
    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    session_path = desktop_session_path(runtime_paths)
    if session_path.exists():
        _require_saved_session_matches(
            session_path,
            user_id=user_id,
            homeserver=homeserver or runtime_matrix_homeserver(runtime_paths),
        )
    else:
        desktop_login(
            user_id=user_id,
            homeserver=homeserver,
            login_method=DesktopLoginMethod.AUTO,
            sso_idp=None,
            open_browser=True,
            cloudflare_access=cloudflare_access,
            replace=False,
            matrix_http_headers_file=matrix_http_headers_file,
            config_path=config_path,
            storage_path=storage_path,
        )
    try:
        path = native_config_path(runtime_paths.storage_root)
        previous, base_revision = _load_setup_config(path)
        controller = PinnedMatrixDevice(controller_user_id, controller_device_id, controller_ed25519)
        check_controller_binding(runtime_paths.storage_root)
        session = load_desktop_session(session_path)
        entry = NativeControllerEntry(
            controller=controller,
            allowed_requester_ids=tuple(allow_requester) if allow_requester else (session.user_id,),
            allowed_agent_names=tuple(allow_agent),
            pairing_id=new_pairing_id(),
        )
        config = _build_setup_config(previous, base_revision=base_revision, entry=entry, allow_app=allow_app)
        config = NativeDesktopConfig.from_payload(config.to_payload(), validate_browser_paths=False)
        verification = _claim_pairing(
            runtime_paths=runtime_paths,
            code=code,
            label=label,
            controller_user_id=controller_user_id,
            controller_device_id=controller_device_id,
            controller_ed25519=controller_ed25519,
            cloudflare_access=cloudflare_access,
            matrix_http_headers_file=matrix_http_headers_file,
        )
        with desktop_host_lock(runtime_paths.storage_root):
            # A competing edit during pairing must not cause us to retire a currently saved pin.
            if _load_setup_config(path)[1] != base_revision:
                raise NativeConfigError(
                    "revision_conflict",
                    "Native desktop configuration changed; reload it and try again.",
                )
            previous_keys = _config_controller_keys(previous)
            new_keys = _config_controller_keys(config)
            for key in new_keys - previous_keys:
                retire_offline_controller(runtime_paths.storage_root, key)
            save_desktop_session(
                session_path,
                replace(session, cloudflare_access=cloudflare_access or session.cloudflare_access),
                expected_session=session,
            )
            save_native_config(path, config, expected_revision=base_revision)
            for key in previous_keys - new_keys:
                retire_offline_controller(runtime_paths.storage_root, key)
    except (DesktopCommandJournalError, DesktopSessionError, ValueError) as exc:
        print_literal("[red]Desktop setup failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None
    _print_pairing_confirmation(code, verification)
    _console.print("Desktop connection saved.")
    if not config.has_local_capability:
        _console.print(
            "Choose what to share before starting: use `mindroom desktop run --allow-app APPLICATION_ID` for one run, "
            "or save folder or shell access with `mindroom desktop access --allow-folder PATH` or "
            "`mindroom desktop access --shell`.",
        )
    _console.print("After confirming in chat, run `mindroom desktop run` to start this connection.")
    _console.print(
        "To set up a separate connection in MindRoom Chat for Mac on Apple silicon, "
        "choose Give Mac Access or send `/desktop` in the agent's room.",
    )


def _load_setup_config(path: Path) -> tuple[NativeDesktopConfig | None, int]:
    from mindroom.desktop.native_config import NativeConfigError, load_native_config  # noqa: PLC0415

    try:
        config = load_native_config(path)
    except NativeConfigError as exc:
        # Setup can replace malformed JSON, but must not overwrite unsafe permissions.
        if exc.code not in {"configuration_missing", "configuration_repair_required"}:
            raise
        return None, exc.revision
    return config, config.revision


def _config_controller_keys(config: NativeDesktopConfig | None) -> frozenset[str]:
    return (
        frozenset(controller_journal_key(entry.controller) for entry in config.controllers)
        if config is not None
        else frozenset()
    )


def _build_setup_config(
    previous: NativeDesktopConfig | None,
    *,
    base_revision: int,
    entry: NativeControllerEntry,
    allow_app: list[str] | None,
) -> NativeDesktopConfig:
    """Apply one CLI setup controller update with the shared single/multi-controller merge rule."""
    from mindroom.desktop.native_config import (  # noqa: PLC0415
        NativeBrowserConfig,
        NativeCaptureConfig,
        NativeDesktopConfig,
        NativeFilesConfig,
        NativeShellConfig,
        merge_single_controller_update,
    )

    controllers, preserve_local_access = merge_single_controller_update(previous, entry)
    if preserve_local_access and previous is not None:
        return replace(
            previous,
            revision=base_revision,
            enabled=True,
            controllers=controllers,
            allowed_app_ids=tuple(allow_app) if allow_app is not None else previous.allowed_app_ids,
        )
    return NativeDesktopConfig(
        revision=base_revision,
        enabled=True,
        controllers=controllers,
        allowed_app_ids=tuple(allow_app) if allow_app is not None else (),
        capture=NativeCaptureConfig(),
        browser=NativeBrowserConfig(),
        files=NativeFilesConfig(),
        shell=NativeShellConfig(),
    )


def _require_saved_session_matches(session_path: Path, *, user_id: str | None, homeserver: str) -> None:
    """Refuse to pair a saved session that belongs to another homeserver or user."""
    from mindroom.desktop.session import DesktopSessionError, load_desktop_session  # noqa: PLC0415

    try:
        session = load_desktop_session(session_path)
    except DesktopSessionError as exc:
        print_literal("[red]Desktop setup failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None
    homeserver_differs = homeserver.rstrip("/") != session.homeserver.rstrip("/")
    user_differs = user_id is not None and user_id != session.user_id
    if homeserver_differs or user_differs:
        print_literal(
            "[red]Desktop setup failed:[/red] ",
            f"The saved session at {session_path} belongs to "
            f"{session.user_id} on {session.homeserver}, not {user_id or session.user_id} on "
            f"{homeserver}. Pass --storage-path for a separate setup, or run "
            "'mindroom desktop login --replace' to replace the saved session.",
            console=_error_console,
        )
        raise typer.Exit(1)


async def _pair_desktop(
    *,
    runtime_paths: RuntimePaths,
    session: DesktopMatrixSession,
    code: str,
    label: str | None = None,
    controller_user_id: str,
    controller_device_id: str,
    controller_ed25519: str,
    http_headers: Mapping[str, str] | None,
) -> str:
    from mindroom.desktop.pairing_client import send_desktop_pairing_claim  # noqa: PLC0415
    from mindroom.desktop.session import open_desktop_client  # noqa: PLC0415
    from mindroom.matrix.device_identity import PinnedMatrixDevice  # noqa: PLC0415

    controller = PinnedMatrixDevice(
        user_id=controller_user_id,
        device_id=controller_device_id,
        ed25519=controller_ed25519,
    )
    owner = await open_desktop_client(session, runtime_paths=runtime_paths, http_headers=http_headers)
    try:
        return await send_desktop_pairing_claim(
            owner,
            controller,
            code=code,
            label=label,
        )
    finally:
        await owner.close()


@desktop_app.command("access", rich_help_panel="Set up and run")
def desktop_access(
    allow_folder: list[Path] | None = typer.Option(  # noqa: B008
        None,
        "--allow-folder",
        help="Add a folder agents may list and read, never write; repeat as needed.",
    ),
    clear_folders: bool = typer.Option(False, "--clear-folders", help="Remove every saved read-only folder."),
    shell: bool | None = typer.Option(
        None,
        "--shell/--no-shell",
        help="Let agents request shell commands, each approved on this computer while the bridge runs.",
    ),
    config_path: Path | None = _CONFIG_PATH_OPTION,
    storage_path: Path | None = _STORAGE_PATH_OPTION,
) -> None:
    """Show or save read-only folders and shell access for the CLI bridge.

    Options you leave out keep their saved values.
    """
    from mindroom.desktop.native_config import (  # noqa: PLC0415
        NativeConfigError,
        native_config_path,
        require_supported_local_access,
        save_native_config,
    )

    if allow_folder and clear_folders:
        _error_console.print("[red]Error:[/red] --clear-folders cannot be combined with --allow-folder.")
        raise typer.Exit(2)
    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    path = native_config_path(runtime_paths.storage_root)
    changed = False
    try:
        config = _saved_enabled_config(path)
        edited = _edited_local_access(config, allow_folder, clear_folders=clear_folders, shell=shell)
        require_supported_local_access(edited)
        if edited != config:
            config = save_native_config(path, edited, expected_revision=config.revision)
            changed = True
    except NativeConfigError as exc:
        print_literal("[red]Desktop access update failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None
    _print_plain(f"Saved Desktop access (revision {config.revision}):")
    _print_plain(f"  Applications: {', '.join(config.allowed_app_ids) or 'none'}")
    _print_plain(f"  Read-only folders: {', '.join(str(root) for root in config.files.roots) or 'none'}")
    _print_plain(
        "  Shell command requests: "
        + ("enabled; each command needs approval on this computer" if config.shell.enabled else "disabled"),
    )
    if shell:
        _error_console.print(_SHELL_WARNING, markup=False, highlight=False)
    if changed:
        _print_plain("Changes apply the next time the bridge starts.")


def _saved_enabled_config(path: Path) -> NativeDesktopConfig:
    """Load the saved, enabled setup that local access belongs to."""
    from mindroom.desktop.native_config import NativeConfigError, load_native_config  # noqa: PLC0415

    try:
        config = load_native_config(path)
    except NativeConfigError as exc:
        if exc.code != "configuration_missing":
            raise
        raise NativeConfigError("configuration_missing", _SETUP_MISSING) from None
    if not config.enabled:
        raise NativeConfigError("configuration_missing", _SETUP_DISABLED)
    return config


def _edited_local_access(
    config: NativeDesktopConfig,
    added: list[Path] | None,
    *,
    clear_folders: bool,
    shell: bool | None,
) -> NativeDesktopConfig:
    """Apply one access edit; saved folders stay even if they have disappeared since they were chosen."""
    from mindroom.desktop.native_config import NativeConfigError  # noqa: PLC0415

    roots = [] if clear_folders else list(config.files.roots)
    for folder in added or ():
        root = folder.expanduser().resolve()
        if not root.is_dir():
            raise NativeConfigError("invalid_request", f"Folder is not an existing directory: {folder}")
        if root not in roots:
            roots.append(root)
    return config.with_local_access(
        {"roots": [str(root) for root in roots]},
        {"enabled": config.shell.enabled if shell is None else shell},
    )


def _print_plain(text: str) -> None:
    """Print local values such as paths without Rich markup or line wrapping."""
    _console.print(text, markup=False, emoji=False, highlight=False, soft_wrap=True)


@desktop_app.command("run", rich_help_panel="Set up and run")
def desktop_run(
    allow_requester: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-requester",
        help="Human Matrix requester allowed to operate this desktop; repeat as needed.",
        rich_help_panel="Access",
    ),
    allow_agent: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-agent",
        help="MindRoom agent name allowed to operate this desktop; repeat as needed.",
        rich_help_panel="Access",
    ),
    allow_app: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--allow-app",
        help="Exact local application ID exposed to the agent; repeat as needed.",
        rich_help_panel="Access",
    ),
    allow_control: bool = typer.Option(
        False,
        "--allow-control",
        help="Enable semantic and fallback app input for a short local lease. Default: apps are observe-only.",
        rich_help_panel="Access",
    ),
    lease_minutes: int = typer.Option(
        15,
        "--lease-minutes",
        min=1,
        max=60,
        help="Local control lease duration.",
        rich_help_panel="Access",
    ),
    shell_auto_approve_minutes: int | None = typer.Option(
        None,
        "--shell-auto-approve-minutes",
        min=1,
        max=60,
        help=(
            "Approve shell commands from every allowed requester and agent automatically for this many minutes "
            "of this run; never saved."
        ),
        rich_help_panel="Access",
    ),
    max_screenshot_width: int | None = typer.Option(
        None,
        "--max-screenshot-width",
        min=320,
        max=3840,
        help="Widest screenshot sent to agents, in pixels; defaults to the saved setup (1568 unless changed).",
        rich_help_panel="Screenshots",
    ),
    jpeg_quality: int | None = typer.Option(
        None,
        "--jpeg-quality",
        min=MIN_JPEG_QUALITY,
        max=MAX_JPEG_QUALITY,
        help="JPEG quality of screenshots sent to agents; defaults to the saved setup (80 unless changed).",
        rich_help_panel="Screenshots",
    ),
    browser_extension: bool | None = typer.Option(
        None,
        "--browser-extension/--no-browser-extension",
        help="Expose stable browser automation via the first-party MindRoom Browser Control extension.",
        rich_help_panel="Browser",
    ),
    browser_executable: Path | None = typer.Option(  # noqa: B008
        None,
        "--browser-executable",
        help="Optional Chrome-family executable path (primarily for profile mode).",
        rich_help_panel="Browser extension",
    ),
    browser_user_data_dir: Path | None = typer.Option(  # noqa: B008
        None,
        "--browser-user-data-dir",
        hidden=True,
    ),
    browser_timeout_seconds: int | None = typer.Option(
        None,
        "--browser-timeout-seconds",
        min=1,
        max=120,
        help="Local desktop browser call timeout.",
        rich_help_panel="Browser extension",
    ),
    controller_user_id: str | None = typer.Option(
        None,
        "--controller-user-id",
        help="Pinned cloud controller Matrix user.",
        rich_help_panel="Controller",
    ),
    controller_device_id: str | None = typer.Option(
        None,
        "--controller-device-id",
        help="Pinned cloud controller device.",
        rich_help_panel="Controller",
    ),
    controller_ed25519: str | None = typer.Option(
        None,
        "--controller-ed25519",
        help="Pinned controller fingerprint.",
        rich_help_panel="Controller",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Set the logging level (DEBUG, INFO, WARNING, ERROR)",
    ),
    cloudflare_access: bool = _CLOUDFLARE_ACCESS_OPTION,
    matrix_http_headers_file: Path | None = _MATRIX_HTTP_HEADERS_FILE_OPTION,
    config_path: Path | None = _CONFIG_PATH_OPTION,
    storage_path: Path | None = _STORAGE_PATH_OPTION,
) -> None:
    """Run the bridge with the saved app, folder, and shell setup.

    Flags override the saved setup for this run only.
    """
    from mindroom.desktop.bridge_session import DesktopWorkerStoppedError  # noqa: PLC0415
    from mindroom.desktop.cloudflare_access import CloudflareAccessError  # noqa: PLC0415
    from mindroom.desktop.native_host import desktop_host_lock  # noqa: PLC0415
    from mindroom.desktop.provider import DesktopProviderError  # noqa: PLC0415
    from mindroom.desktop.session import (  # noqa: PLC0415
        DesktopSessionError,
        desktop_http_headers,
        desktop_session_path,
        load_desktop_session,
    )
    from mindroom.logging_config import setup_logging  # noqa: PLC0415
    from mindroom.matrix.olm_to_device import OlmToDeviceError  # noqa: PLC0415

    if browser_user_data_dir is not None:
        _error_console.print("[yellow]Warning:[/yellow] --browser-user-data-dir is deprecated and ignored.")
    runtime_paths = _activate_desktop_runtime(config_path, storage_path=storage_path)
    setup_logging(level=log_level.upper(), runtime_paths=runtime_paths)
    try:
        with desktop_host_lock(runtime_paths.storage_root):
            config, preserved_controller_keys, defer_legacy_import = _resolve_run_config(
                runtime_paths.storage_root,
                controller_fields=(controller_user_id, controller_device_id, controller_ed25519),
                allow_requester=allow_requester,
                allow_agent=allow_agent,
                allow_app=allow_app,
                max_screenshot_width=max_screenshot_width,
                jpeg_quality=jpeg_quality,
                browser_extension=browser_extension,
                browser_executable=browser_executable,
                browser_timeout_seconds=browser_timeout_seconds,
            )
            _require_saved_shell_for_auto_approval(config, shell_auto_approve_minutes)
            _validate_browser_options(
                enabled=config.browser.enabled,
                executable_path=config.browser.executable_path if config.browser.enabled else browser_executable,
            )
            session = load_desktop_session(desktop_session_path(runtime_paths))
            http_headers = desktop_http_headers(
                session.homeserver,
                matrix_http_headers_file,
                cloudflare_access=cloudflare_access or session.cloudflare_access,
            )
            # Folder and shell access need no GUI runtime or macOS GUI permissions.
            if config.allowed_app_ids:
                _ensure_desktop_dependencies(runtime_paths)
            asyncio.run(
                _run_bridge(
                    runtime_paths=runtime_paths,
                    session=session,
                    config=config,
                    preserved_controller_keys=preserved_controller_keys,
                    defer_legacy_import=defer_legacy_import,
                    allow_control=allow_control,
                    lease_minutes=lease_minutes,
                    shell_auto_approve_minutes=shell_auto_approve_minutes,
                    http_headers=http_headers,
                ),
            )
    except KeyboardInterrupt:
        _console.print("\n[yellow]Desktop bridge stopped.[/yellow]")
    except (
        CloudflareAccessError,
        DesktopCommandJournalError,
        DesktopProviderError,
        DesktopWorkerStoppedError,
        ValueError,
        DesktopSessionError,
        OlmToDeviceError,
    ) as exc:
        print_literal("[red]Desktop bridge failed:[/red] ", exc, console=_error_console)
        raise typer.Exit(1) from None


def _resolve_run_config(
    storage_root: Path,
    *,
    controller_fields: tuple[str | None, str | None, str | None],
    allow_requester: list[str] | None,
    allow_agent: list[str] | None,
    allow_app: list[str] | None,
    max_screenshot_width: int | None,
    jpeg_quality: int | None,
    browser_extension: bool | None,
    browser_executable: Path | None,
    browser_timeout_seconds: int | None,
) -> tuple[NativeDesktopConfig, frozenset[str], bool]:
    """Resolve a run, which saved pins to preserve, and whether to defer legacy receipt import."""
    from mindroom.desktop.native_config import (  # noqa: PLC0415
        NativeBrowserConfig,
        NativeCaptureConfig,
        NativeConfigError,
        NativeControllerEntry,
        NativeDesktopConfig,
        load_native_config,
        native_config_path,
    )
    from mindroom.matrix.device_identity import PinnedMatrixDevice  # noqa: PLC0415

    try:
        config = load_native_config(native_config_path(storage_root))
    except NativeConfigError as exc:
        if exc.code != "configuration_missing":
            raise
        config = None
    saved_keys = _config_controller_keys(config)
    saved_primary = controller_journal_key(config.controller) if config is not None and config.controllers else None
    if any(field is not None for field in controller_fields):
        user_id, device_id, fingerprint = controller_fields
        if user_id is None or device_id is None or fingerprint is None:
            msg = "Provide all three --controller options together, or omit them to use saved setup."
            raise NativeConfigError("invalid_request", msg)
        controller = PinnedMatrixDevice(user_id, device_id, fingerprint)
        matched = next(
            (entry for entry in (config.controllers if config is not None else ()) if entry.controller == controller),
            None,
        )
        if config is None or matched is None:
            if not allow_requester or not allow_agent or not allow_app:
                msg = "A new controller requires --allow-requester, --allow-agent, and --allow-app."
                raise NativeConfigError("invalid_request", msg)
            # Folder and shell authority never carries over to a different controller.
            config = NativeDesktopConfig(
                revision=0,
                enabled=True,
                controllers=(NativeControllerEntry(controller, tuple(allow_requester), tuple(allow_agent)),),
                allowed_app_ids=tuple(allow_app),
                capture=NativeCaptureConfig(),
                browser=NativeBrowserConfig(),
            )
        else:
            config = replace(config, controllers=(matched,))
    if config is None:
        raise NativeConfigError("configuration_missing", _SETUP_MISSING)
    if not config.enabled:
        raise NativeConfigError("configuration_missing", _SETUP_DISABLED)
    updated_controllers = tuple(
        replace(
            entry,
            allowed_requester_ids=tuple(allow_requester)
            if allow_requester is not None
            else entry.allowed_requester_ids,
            allowed_agent_names=tuple(allow_agent) if allow_agent is not None else entry.allowed_agent_names,
        )
        for entry in config.controllers
    )
    config = replace(
        config,
        controllers=updated_controllers,
        allowed_app_ids=tuple(allow_app) if allow_app is not None else config.allowed_app_ids,
        capture=replace(
            config.capture,
            max_screenshot_width=max_screenshot_width
            if max_screenshot_width is not None
            else config.capture.max_screenshot_width,
            jpeg_quality=jpeg_quality if jpeg_quality is not None else config.capture.jpeg_quality,
        ),
        browser=replace(
            config.browser,
            enabled=browser_extension if browser_extension is not None else config.browser.enabled,
            executable_path=browser_executable.expanduser().resolve()
            if browser_executable is not None
            else config.browser.executable_path,
            timeout_seconds=browser_timeout_seconds
            if browser_timeout_seconds is not None
            else config.browser.timeout_seconds,
        ),
    )
    if not config.has_local_capability:
        msg = (
            "To choose and save access in MindRoom Chat for Mac on Apple silicon, open Give Mac Access or send "
            "`/desktop` in the agent's room. For CLI use, run "
            "`mindroom desktop run --allow-app APPLICATION_ID` for one run, or save folder or shell access with "
            "`mindroom desktop access --allow-folder PATH` or `mindroom desktop access --shell` before `mindroom desktop run`."
        )
        raise NativeConfigError("configuration_missing", msg)
    defer_legacy_import = saved_primary is not None and saved_primary != controller_journal_key(config.controller)
    return config, saved_keys - _config_controller_keys(config), defer_legacy_import


def _require_saved_shell_for_auto_approval(config: NativeDesktopConfig, minutes: int | None) -> None:
    """Refuse a transient shell grant when shell requests are not saved as enabled."""
    if minutes is not None and not config.shell.enabled:
        msg = "--shell-auto-approve-minutes requires saved shell access; enable it with `mindroom desktop access --shell`."
        raise ValueError(msg)


def _validate_browser_options(
    *,
    enabled: bool,
    executable_path: Path | None,
) -> None:
    """Reject a browser executable override that cannot be used."""
    if not enabled and executable_path is not None:
        _error_console.print(
            "[red]Error:[/red] --browser-executable requires --browser-extension.",
        )
        raise typer.Exit(2)
    if executable_path is not None and not executable_path.expanduser().is_file():
        print_literal("[red]Error:[/red] Browser executable does not exist: ", executable_path, console=_error_console)
        raise typer.Exit(2)


@dataclass(frozen=True, slots=True)
class _BridgeRunDeps:
    """macOS and Matrix collaborators of one terminal bridge run; the defaults import their modules on first call."""

    request_permissions: Callable[[], None] = _request_required_desktop_permissions
    session: DesktopBridgeSessionDeps | None = None


_DEFAULT_BRIDGE_RUN_DEPS = _BridgeRunDeps()


async def _run_bridge(
    *,
    runtime_paths: RuntimePaths,
    session: DesktopMatrixSession,
    config: NativeDesktopConfig,
    allow_control: bool,
    lease_minutes: int,
    shell_auto_approve_minutes: int | None = None,
    preserved_controller_keys: frozenset[str] = frozenset(),
    defer_legacy_import: bool = False,
    http_headers: Mapping[str, str] | None = None,
    deps: _BridgeRunDeps = _DEFAULT_BRIDGE_RUN_DEPS,
) -> None:
    """Run one terminal-owned bridge until a worker ends; control and auto-approval last this run only."""
    from mindroom.desktop.bridge_session import first_worker_exit, start_desktop_bridge_session  # noqa: PLC0415

    # Folder and shell access need no GUI permissions.
    if config.allowed_app_ids:
        deps.request_permissions()
    run = await start_desktop_bridge_session(
        config,
        session,
        runtime_paths=runtime_paths,
        http_headers=http_headers,
        preserved_controller_keys=preserved_controller_keys,
        defer_legacy_import=defer_legacy_import,
        control_lease_seconds=lease_minutes * 60 if allow_control else None,
        shell_auto_approve_seconds=None if shell_auto_approve_minutes is None else shell_auto_approve_minutes * 60,
        deps=deps.session,
    )
    approvals: asyncio.Task[None] | None = None
    try:
        _announce_bridge(
            config,
            allow_control=allow_control,
            lease_minutes=lease_minutes,
            shell_auto_approve_minutes=shell_auto_approve_minutes,
        )
        workers = run.workers
        if config.shell.enabled:
            # Terminal approval needs termios; the session already refused shell access without POSIX.
            from mindroom.desktop.shell_prompt import serve_terminal_shell_approvals  # noqa: PLC0415

            approvals = asyncio.create_task(
                serve_terminal_shell_approvals(run.bridge, input_fd=_terminal_input_fd(), output=sys.stdout),
                name="desktop_shell_approvals",
            )
            workers = (*workers, approvals)
        raise await first_worker_exit(workers)
    finally:
        # The terminal stops reading before stopping the bridge settles pending approval.
        if approvals is not None:
            approvals.cancel()
            await asyncio.gather(approvals, return_exceptions=True)
        await run.close()
        if approvals is not None:
            _console.print("Shell access revoked; pending and running shell commands were stopped.")


def _terminal_input_fd() -> int | None:
    """Return standard input's descriptor for local shell approvals, or None when the process has none."""
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _announce_bridge(
    config: NativeDesktopConfig,
    *,
    allow_control: bool,
    lease_minutes: int,
    shell_auto_approve_minutes: int | None,
) -> None:
    """Show the locally granted authority; the observe-only input mode describes applications only."""
    _console.print("[green]Desktop bridge online.[/green]")
    if len(config.controllers) == 1:
        _print_plain(f"Allowed requesters: {', '.join(sorted(config.allowed_requester_ids))}")
        _print_plain(f"Allowed agents: {', '.join(sorted(config.allowed_agent_names))}")
    else:
        _print_plain("Controllers:")
        for entry in config.controllers:
            requesters = ", ".join(sorted(entry.allowed_requester_ids))
            agents = ", ".join(sorted(entry.allowed_agent_names))
            _print_plain(
                f"  - {entry.controller.user_id} ({entry.controller.device_id}): "
                f"requesters={requesters}; agents={agents}",
            )
    if config.allowed_app_ids:
        mode = f"control enabled for {lease_minutes} minute(s)" if allow_control else "observe-only"
        _print_plain(f"Applications ({mode}): {', '.join(sorted(config.allowed_app_ids))}")
    else:
        _print_plain("Applications: none")
    _print_plain(f"Read-only folders: {', '.join(str(root) for root in config.files.roots) or 'none'}")
    if not config.shell.enabled:
        _print_plain("Shell commands: disabled")
    else:
        _print_plain(
            "Shell commands: enabled with your full account access; each command needs your approval in this terminal.",
        )
        if shell_auto_approve_minutes is not None:
            from mindroom.desktop.shell_prompt import auto_approval_notice  # noqa: PLC0415

            _print_plain(auto_approval_notice(shell_auto_approve_minutes))
    if config.browser.enabled:
        _console.print("MindRoom browser extension: enabled with stable on-demand tab automation")


@desktop_app.command("install-browser-extension", rich_help_panel="Set up and run")
def desktop_install_browser_extension(
    extension_dir: Path | None = typer.Option(  # noqa: B008
        None,
        "--extension-dir",
        help="Destination directory for the synced unpacked browser extension.",
    ),
    host_executable: Path | None = typer.Option(  # noqa: B008
        None,
        "--host-executable",
        help="Explicit Native Messaging host executable path (defaults to MindRoom helper/launcher).",
    ),
    all_browsers: bool = typer.Option(
        False,
        "--all-browsers",
        help="Write Native Messaging manifests for all supported Chromium browsers even if not detected.",
    ),
) -> None:
    """Install the MindRoom browser extension and native host."""
    from mindroom.desktop.browser_extension_install import install_browser_extension  # noqa: PLC0415

    try:
        result = install_browser_extension(
            extension_dir=extension_dir,
            host_executable=host_executable,
            include_missing_browsers=all_browsers,
        )
    except (ValueError, OSError) as exc:
        print_literal("Could not install browser extension: ", exc, console=_error_console)
        raise typer.Exit(1) from exc
    print_literal("Extension directory: ", result.extension_dir, console=_console)
    _print_plain(f"Extension ID: {result.extension_id}")
    print_literal("Native Messaging host: ", result.host_executable, console=_console)
    if result.manifests:
        _print_plain("Registered Native Messaging manifests:")
        for item in result.manifests:
            print_literal(f"  - {item.browser_name}: ", item.manifest_path, console=_console)
    if not result.inspection["browsers"]:
        _print_plain(
            "No installed Chromium-family browsers were detected. Pass --all-browsers to pre-register manifests.",
        )
    registration_failed = False
    for browser in result.inspection["browsers"]:
        if error := browser["error"]:
            print_literal(f"{browser['browser_name']}: ", error["message"], console=_error_console)
            registration_failed = True
    if registration_failed:
        raise typer.Exit(1)
    _print_plain(f"Chrome Web Store: {MINDROOM_CHROME_WEB_STORE_URL}")
    _print_plain(
        "Next step: install MindRoom Browser Control from the Chrome Web Store above, or use 'Load unpacked' "
        "in chrome://extensions or brave://extensions with Developer mode enabled, then select the Extension directory.",
    )
    _print_plain(
        "Already using the unpacked extension? Choose Reload in its popup. If there is no prompt, "
        "reload it once from your browser's extensions page.",
    )


__all__ = [
    "desktop_access",
    "desktop_app",
    "desktop_install_browser_extension",
    "desktop_login",
    "desktop_native_app",
    "desktop_pair",
    "desktop_run",
    "desktop_setup",
]
