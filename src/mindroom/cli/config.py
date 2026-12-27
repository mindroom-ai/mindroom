"""Configuration management CLI subcommands for MindRoom."""

from __future__ import annotations

import io
import json
import logging
import os
import platform
import secrets
import shlex
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

import typer
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax

from mindroom import constants
from mindroom.atomic_file import atomic_write_bytes_at, existing_file_mode
from mindroom.cli.agent_docs import ensure_config_agent_docs
from mindroom.cli.env_file import env_assignments, format_env_assignment, upsert_env_values, write_private_env_text
from mindroom.cli.help_format import PanelOrderedGroup, examples
from mindroom.cli.interactive import confirm, secret, section, select, terminal_is_interactive, text
from mindroom.cli.setup_matrix import (
    MatrixServerPreset as _MatrixServerPreset,
)
from mindroom.cli.setup_matrix import (
    StarterMatrixSelection,
    custom_matrix_env_updates,
    ensure_kept_env_compatible,
    hosted_matrix_selection,
    is_self_hosted_placeholder,
    render_matrix_env_block,
    resolve_interactive_matrix_server,
    unconfigured_self_hosted_matrix_selection,
)
from mindroom.cli.setup_wizard import (
    CODEX_CONNECTION_GUIDANCE,
    PROVIDER_CHOICES,
    StarterModelSelection,
    WizardIO,
    default_model_selection,
    normalize_provider_preset,
    preset_api_key_env,
    print_setup_summary,
    prompt_provider_preset,
    resolve_interactive_setup,
)
from mindroom.cli.setup_wizard import PROVIDER_PRESETS as _PROVIDER_PRESETS
from mindroom.cli.setup_wizard import ProviderPreset as _ProviderPreset
from mindroom.model_defaults import (
    AZURE_OPENAI_API_VERSION_DEFAULT,
    CONFIG_INIT_MODEL_ALTERNATIVES,
    LLAMA_CPP_BASE_URL_DEFAULT,
    LLAMA_CPP_GEMMA,
    LLAMA_CPP_QWEN,
    LOCAL_OPENAI_API_KEY_DEFAULT,
    OLLAMA_GEMMA,
    OLLAMA_HOST_DEFAULT,
    OLLAMA_QWEN,
    SENTENCE_TRANSFORMERS_DEFAULT,
    ModelPreset,
    llama_cpp_server_command,
)
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.providers.names import provider_route
from mindroom.runtime_env_policy import (
    ALLOW_UNAUTHENTICATED_DASHBOARD_ENV,
    AWS_ENV_BY_KEY,
    AZURE_OPENAI_ENV_BY_KEY,
    CONTROL_STATE_PATH_ENV,
    CREDENTIALS_ENCRYPTION_KEY_ENV,
    ENV_TEMPLATE_PLACEHOLDERS,
    VERTEXAI_CLAUDE_ENV_BY_KEY,
    is_unset_env_value,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.ai_policy_audit import AIPolicyAuditReport
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths

__all__ = [
    "CONFIG_PATH_OPTION",
    "DEFAULT_API_HOST",
    "DEFAULT_API_PORT",
    "activate_cli_runtime",
    "automation_reference_issues",
    "check_env_keys",
    "config_ai_policy",
    "config_app",
    "config_edit",
    "config_init",
    "config_path_cmd",
    "config_resolve",
    "config_show",
    "config_use_local_model",
    "config_validate",
    "console",
    "create_first_run_config",
    "ensure_dashboard_api_key",
    "find_missing_env_variables",
    "format_validation_errors",
    "load_config_quiet",
    "print_config_search_locations",
    "print_literal",
    "warn_dashboard_without_key",
]

console = Console()
# Warnings go to stderr so `config init --print` output stays valid YAML.
_err_console = Console(stderr=True)


def print_literal(markup: str, text: object, suffix: str = "", *, console: Console = console) -> None:
    """Print fixed Rich markup, then text shown as is, then optional fixed markup, with no markup or emoji codes read from the text.

    The line is not wrapped at the terminal width, so a path or error in it stays whole in logs read at any width.
    It prints on the shared console unless the caller passes its own, such as a stderr console.
    """
    console.print(markup, console.highlighter(str(text)), suffix, sep="", soft_wrap=True)


config_app = typer.Typer(
    cls=PanelOrderedGroup,
    name="config",
    help="Create, edit, and validate config.yaml.",
    rich_markup_mode="rich",
    no_args_is_help=True,
)

# Reusable option definitions
CONFIG_PATH_OPTION: Path | None = typer.Option(
    None,
    "--path",
    "-p",
    help="Override auto-detection and use this config file path.",
)

_PUBLIC_HOSTED_ENV_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("MATRIX_HOMESERVER", constants.DEFAULT_MATRIX_HOMESERVER),
    ("MATRIX_SERVER_NAME", "mindroom.chat"),
    ("MINDROOM_PROVISIONING_URL", constants.DEFAULT_MATRIX_HOMESERVER),
    ("MINDROOM_NAMESPACE", ""),
    ("MATRIX_REGISTRATION_TOKEN", ""),
)
_MATRIX_SERVER_CHOICES_TEXT = "self-hosted or mindroom.chat"
_MATRIX_SERVER_HELP = (
    "Matrix defaults: self-hosted = configure your own homeserver; mindroom.chat = hosted Matrix pairing defaults."
)
_PROVIDER_HELP = "Default model provider for the generated config."
_PROVIDER_CHOICES_TEXT = f"{', '.join(PROVIDER_CHOICES[:-1])}, or {PROVIDER_CHOICES[-1]}"


def _wizard_io() -> WizardIO:
    """Bind the shared console and interactive prompt callables for the setup wizard."""
    return WizardIO(
        console=console,
        print_literal=print_literal,
        select=select,
        confirm=confirm,
        secret=secret,
        text=text,
    )


@dataclass(frozen=True, slots=True)
class _ConfigInitSelection:
    """Resolved Matrix server, model provider, and `.env` overwrite decisions for `config init`."""

    matrix: StarterMatrixSelection
    models: StarterModelSelection
    provider_api_key: str | None
    replace_env_file: bool
    saved_key_assignment: str | None = field(repr=False)
    detection_runtime: RuntimePaths
    interactive_wizard: bool
    interactive_provider_wizard: bool


def _config_init_owner_user_id(runtime_paths: RuntimePaths) -> str | None:
    """Return the paired owner MXID available to config init, warning when a persisted one cannot be used."""
    from mindroom.cli.owner import parse_owner_matrix_user_id  # noqa: PLC0415

    raw_owner_user_id = (runtime_paths.env_value(constants.OWNER_MATRIX_USER_ID_ENV) or "").strip()
    owner_user_id = parse_owner_matrix_user_id(raw_owner_user_id)
    if raw_owner_user_id and owner_user_id is None:
        source = (
            "the environment"
            if not is_unset_env_value(
                constants.OWNER_MATRIX_USER_ID_ENV,
                runtime_paths.process_env.get(constants.OWNER_MATRIX_USER_ID_ENV, ""),
            )
            else str(runtime_paths.env_path)
        )
        _err_console.print(
            f"[yellow]Warning:[/yellow] {constants.OWNER_MATRIX_USER_ID_ENV} in {escape(source)} "
            f"is not a valid Matrix user ID ({escape(repr(raw_owner_user_id))}), "
            "so the owner placeholders in config.yaml were left for you to replace.",
            emoji=False,
            soft_wrap=True,
        )
    return owner_user_id


def _default_mind_workspace(storage_root: Path) -> Path:
    """Return the shared single-user starter Mind workspace inside the canonical agent workspace."""
    from mindroom.tool_system.worker_routing import agent_workspace_root_path  # noqa: PLC0415

    return agent_workspace_root_path(storage_root, "mind")


_MIND_CONFIG_PATH_NOTE_START = "<!-- mindroom:config-path:start -->"
_MIND_CONFIG_PATH_NOTE_END = "<!-- mindroom:config-path:end -->"


def _ensure_mind_workspace(workspace_path: Path, *, config_path: Path, force: bool) -> None:
    """Create the default Mind workspace files used by starter configs.

    Worker code can write this workspace, so TOOLS.md is read and replaced without following links.
    A rewrite keeps the permissions TOOLS.md already has.
    """
    from mindroom.workspaces import ensure_workspace_template  # noqa: PLC0415

    ensure_workspace_template(workspace_path, template="mind", force=force)
    note = (
        f"{_MIND_CONFIG_PATH_NOTE_START}\n"
        "## MindRoom Installation\n\n"
        f"- Active config file: {json.dumps(str(config_path.resolve()))}\n"
        f"{_MIND_CONFIG_PATH_NOTE_END}"
    )
    with open_directory_within_root(workspace_path) as workspace_fd:
        content = read_regular_file_within_root(workspace_fd, "TOOLS.md").decode("utf-8")
        start = content.find(_MIND_CONFIG_PATH_NOTE_START)
        end = content.find(_MIND_CONFIG_PATH_NOTE_END, start)
        if start >= 0 and end >= 0:
            end += len(_MIND_CONFIG_PATH_NOTE_END)
            updated = f"{content[:start]}{note}{content[end:]}"
        else:
            updated = f"{content.rstrip()}\n\n{note}\n"
        if updated != content:
            file_mode = existing_file_mode(workspace_fd, "TOOLS.md")
            atomic_write_bytes_at(
                workspace_fd,
                "TOOLS.md",
                updated.encode("utf-8"),
                file_mode=0o644 if file_mode is None else file_mode,
            )


def _fresh_credentials_key(paths: constants.RuntimePaths, saved_assignment: str) -> str | None:
    if saved_assignment or paths.env_value(CREDENTIALS_ENCRYPTION_KEY_ENV):
        return None
    try:
        if not any(paths.storage_root.iterdir()):
            return secrets.token_urlsafe(32)
    except FileNotFoundError:
        return secrets.token_urlsafe(32)
    except OSError:
        pass  # An unreadable storage root is not known to be fresh.
    print_literal(
        "",
        "Matrix sign-in needs MINDROOM_CREDENTIALS_ENCRYPTION_KEY, but setting it makes existing plaintext "
        "credentials unreadable; see https://docs.mindroom.chat/connections-portal/#matrix-account.",
    )
    return None


def _write_env_file(
    runtime_paths: constants.RuntimePaths,
    matrix_selection: StarterMatrixSelection,
    selected_preset: _ProviderPreset,
    *,
    replace_existing: bool,
    saved_key_assignment: str,
    generate_dashboard_key: bool = True,
    preserve_matrix_settings: bool = False,
    provider_api_key: str | None = None,
    model_selection: StarterModelSelection | None = None,
    ollama_host: str | None = None,
) -> bool:
    """Create or update .env and return whether the file changed."""
    env_path = runtime_paths.env_path
    key = _fresh_credentials_key(runtime_paths, saved_key_assignment)
    if not env_path.exists() or replace_existing:
        existed = env_path.exists()
        content = _env_template(
            matrix_selection,
            selected_preset,
            runtime_paths.storage_root,
            provider_api_key,
            generate_dashboard_key=generate_dashboard_key,
            credential_key_assignment=saved_key_assignment
            or (format_env_assignment(CREDENTIALS_ENCRYPTION_KEY_ENV, key) if key else ""),
            model_selection=model_selection,
            ollama_host=ollama_host,
        )
        write_private_env_text(env_path, content)
        print_literal(
            "[green]Env file overwritten:[/green] " if existed else "[green]Env file created:[/green] ",
            env_path,
        )
        return True

    # Cross-server kept `.env` files are refused earlier by `ensure_kept_env_compatible`,
    # so keeping `.env` only runs on the same server (or an unconfigured `.env`): hosted
    # selections replace any unconfigured self-hosted placeholder and append missing hosted
    # defaults; custom servers upsert same-server keys while preserving skipped secrets and owner.
    if preserve_matrix_settings:
        changed = False
    elif matrix_selection.is_hosted:
        from dotenv import dotenv_values  # noqa: PLC0415

        existing_env = dotenv_values(env_path, encoding="utf-8-sig")
        replaced_placeholder = False
        if is_self_hosted_placeholder(existing_env.get("MATRIX_HOMESERVER")):
            upsert_env_values(env_path, {"MATRIX_HOMESERVER": constants.DEFAULT_MATRIX_HOMESERVER})
            replaced_placeholder = True
        changed = (
            _append_missing_env_defaults(
                env_path,
                _PUBLIC_HOSTED_ENV_DEFAULTS,
                title="Hosted Matrix defaults for mindroom.chat",
            )
            or replaced_placeholder
        )
    elif matrix_selection.configured:
        from dotenv import dotenv_values  # noqa: PLC0415

        existing_env = dotenv_values(env_path, encoding="utf-8-sig")
        upsert_env_values(env_path, custom_matrix_env_updates(matrix_selection, existing_env=existing_env))
        changed = True
    else:
        changed = False
    if changed:
        print_literal("[green]Env file updated:[/green] ", env_path)
    # `mindroom run` serves the dashboard on every interface by default, so a kept
    # .env without a dashboard key gets one; an explicitly empty key in .env is the
    # open-access opt-out, and an exported key wins over .env, but an exported blank does not.
    if (
        generate_dashboard_key
        and is_unset_env_value(
            "MINDROOM_API_KEY",
            os.environ.get("MINDROOM_API_KEY", ""),
        )
        and _append_missing_env_defaults(
            env_path,
            (("MINDROOM_API_KEY", _new_dashboard_api_key()),),
            title="Dashboard API key protecting /api/*; the dashboard login page asks for it",
        )
    ):
        # A service already running without a key reads .env only at startup.
        print_literal(
            "[green]Generated MINDROOM_API_KEY in[/green] ",
            env_path,
            "; restart MindRoom if it is already running to apply it.",
        )
        changed = True
    if key is not None and not _append_missing_env_defaults(
        env_path,
        ((CREDENTIALS_ENCRYPTION_KEY_ENV, key),),
        title="Key for stored credentials; back it up and do not change it",
    ):
        upsert_env_values(env_path, {CREDENTIALS_ENCRYPTION_KEY_ENV: key})
    if provider_api_key and (env_key := preset_api_key_env(selected_preset)):
        upsert_env_values(env_path, {env_key: provider_api_key})
        print_literal("[green]Env file updated:[/green] ", f"{env_path} ({env_key})")
        changed = True
    return changed or key is not None


def _append_missing_env_defaults(
    env_path: Path,
    defaults: tuple[tuple[str, str], ...],
    *,
    title: str,
) -> bool:
    """Append missing env defaults without changing existing user-owned values."""
    from dotenv import dotenv_values  # noqa: PLC0415

    try:
        current_content = env_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        current_content = ""
    existing_values = dotenv_values(stream=io.StringIO(current_content.removeprefix("\ufeff")), interpolate=False)
    missing_defaults = [(key, value) for key, value in defaults if existing_values.get(key) is None]
    if not missing_defaults:
        return False

    separator = ""
    if current_content:
        separator = "" if current_content.endswith("\n") else "\n"
        if current_content.strip():
            separator += "\n"

    appended_lines = [f"# {title}", *(f"{key}={value}" for key, value in missing_defaults)]
    appended_content = "\n".join(appended_lines)
    write_private_env_text(env_path, f"{current_content}{separator}{appended_content}\n")
    return True


def _replacement_key_assignment(paths: RuntimePaths, *, force: bool, no_input: bool) -> str | None:
    """Decide whether to replace .env and capture its key before any setup work."""
    if (
        paths.env_path.exists()
        and not force
        and (no_input or not typer.confirm(f"Overwrite existing .env file ({paths.env_path})?", default=False))
    ):
        return None
    return env_assignments(paths.env_path, CREDENTIALS_ENCRYPTION_KEY_ENV, resolve_from=paths.process_env)


def _config_init_env_hint(
    matrix_selection: StarterMatrixSelection,
    selected_preset: _ProviderPreset,
) -> str:
    """Return the env setup hint shown after `mindroom config init`."""
    setup = _PROVIDER_PRESETS[selected_preset].setup
    if matrix_selection.configured:
        return setup.hosted if setup else "Set your API keys (Matrix homeserver is prefilled)"
    return setup.self_hosted if setup else "Set your API keys and Matrix homeserver"


def _print_config_init_next_steps(
    env_path: Path,
    *,
    env_changed: bool,
    matrix_selection: StarterMatrixSelection,
    model_selection: StarterModelSelection,
) -> None:
    """Print post-init guidance for the selected Matrix server and provider."""
    selected_preset, setup_hint = model_selection.primary_preset, model_selection.setup_hint
    if selected_preset == "codex" and not model_selection.ready and not setup_hint:
        setup_hint = f"Open {CODEX_CONNECTION_GUIDANCE}"
    console.print("\nNext steps:")
    if env_changed:
        if model_selection.ready or setup_hint:
            if not matrix_selection.configured:
                print_literal("  [cyan]Edit[/cyan] ", env_path, "  Set your Matrix homeserver")
        else:
            env_hint = _config_init_env_hint(matrix_selection, selected_preset)
            print_literal("  [cyan]Edit[/cyan] ", env_path, f"  {env_hint}")
    if not model_selection.ready and not model_selection.uses_detected_ollama_models:
        _print_local_model_commands(selected_preset)
    console.print("  [cyan]mindroom config edit[/cyan]      Customize your config")
    console.print("  [cyan]mindroom config validate[/cyan]  Verify it's valid")
    console.print("  [cyan]mindroom run[/cyan]              Start the system")
    if setup_hint:
        print_literal("  ", setup_hint)
    if matrix_selection.is_hosted:
        console.print("  On first run, MindRoom prints a link to approve with your MindRoom Chat account.")
    elif matrix_selection.uses_provisioning:
        console.print("  On first run, MindRoom prints a link to approve with your Matrix account.")


def _print_local_model_commands(selected_preset: _ProviderPreset) -> None:
    """Print the commands that start the local model server for local presets."""
    if selected_preset == "ollama":
        console.print(f"  [cyan]ollama pull {OLLAMA_GEMMA}[/cyan]         Pull the default local model")
        console.print(f"  [cyan]ollama pull {OLLAMA_QWEN}[/cyan]   Pull the larger local model option")
    if selected_preset == "llama_cpp":
        # Each command is longer than a narrow terminal; a wrapped one breaks when copied.
        console.print(
            f"  [cyan]{llama_cpp_server_command(LLAMA_CPP_GEMMA)}[/cyan]  Start the default local model server",
            soft_wrap=True,
        )
        console.print(
            f"  [cyan]{llama_cpp_server_command(LLAMA_CPP_QWEN)}[/cyan]  Start the larger local model option",
            soft_wrap=True,
        )


def _config_discovery_env(path: Path | None) -> dict[str, str]:
    """Return the exported env snapshot used for config discovery and display."""
    process_env = constants.exported_process_env()
    if path is not None:
        process_env["MINDROOM_CONFIG_PATH"] = str(path.expanduser().resolve())
    return process_env


def print_config_search_locations(process_env: Mapping[str, str], *, title: str) -> None:
    """Print the config search locations used by CLI commands, numbered and labeled with whether each exists."""
    console.print(title)
    for i, loc in enumerate(constants.config_search_locations(process_env), 1):
        print_literal(f"  {i}. ", loc, " ([green]exists[/green])" if loc.exists() else " ([dim]not found[/dim])")


def _yaml_syntax(content: str, *, line_numbers: bool, word_wrap: bool) -> Syntax:
    """Return the shared Rich YAML renderer used by config display commands."""
    return Syntax(content, "yaml", theme="monokai", line_numbers=line_numbers, word_wrap=word_wrap)


def activate_cli_runtime(
    path: Path | None = None,
    *,
    storage_path: Path | None = None,
) -> RuntimePaths:
    """Resolve the primary runtime for one CLI command from its config and storage path options."""
    return constants.resolve_primary_runtime_paths(config_path=path, storage_path=storage_path)


def _get_editor() -> str:
    """Get the user's preferred editor.

    Checks $EDITOR, then $VISUAL, then falls back to platform defaults.
    """
    for env_var in ("EDITOR", "VISUAL"):
        editor = os.environ.get(env_var)
        if editor:
            return editor

    if platform.system() == "Windows":
        return "notepad"

    for editor in ("nano", "vim", "vi"):
        if shutil.which(editor):
            return editor

    return "vi"


def format_validation_errors(
    exc: Exception,
    config_path: Path | None = None,
) -> None:
    """Print config validation errors in a user-friendly format."""
    from mindroom.config.main import iter_config_validation_messages  # noqa: PLC0415

    if config_path:
        print_literal("[red]Error:[/red] Invalid configuration in ", config_path, "\n")
    else:
        console.print("[red]Error:[/red] Invalid configuration\n")
    console.print("Issues found:")
    # A location or message can quote a config key, which may contain brackets Rich reads as markup.
    for location, message in iter_config_validation_messages(exc):
        display_location = location.replace(" → ", " -> ")
        print_literal("  [red]*[/red] ", f"{display_location}: {message}")
    console.print("\nFix these issues:")
    console.print("  [cyan]mindroom config edit[/cyan]      Edit your config")
    console.print("  [cyan]mindroom config validate[/cyan]  Check config after editing")


@config_app.command(
    "init",
    rich_help_panel="Create and edit",
    epilog=examples(
        ("mindroom config init", "Interactive setup wizard"),
        ("mindroom config init --provider anthropic", "With Anthropic models"),
        ("mindroom config init --matrix-server self-hosted", "For your own homeserver"),
        ("mindroom config init --print", "Print instead of writing"),
    ),
)
def config_init(
    path: Path | None = typer.Option(  # noqa: B008
        None,
        "--path",
        "-p",
        help="Where to create the config file (default: auto-detected, usually ~/.mindroom/config.yaml).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing config without prompting.",
    ),
    matrix_server: str | None = typer.Option(
        None,
        "--matrix-server",
        help=f"{_MATRIX_SERVER_HELP} Choices: {_MATRIX_SERVER_CHOICES_TEXT}.",
        show_default="mindroom.chat",
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help=f"{_PROVIDER_HELP} Choices: {_PROVIDER_CHOICES_TEXT}.",
    ),
    print_config: bool = typer.Option(
        False,
        "--print",
        help="Print generated config YAML with syntax highlighting instead of writing files.",
    ),
    no_input: bool = typer.Option(
        False,
        "--no-input",
        help="Never prompt: keep an existing config.yaml unchanged, create anything missing, and use the default provider preset.",
    ),
) -> None:
    """Create a starter config.yaml with a personal agent and model.

    Generates a YAML config with the Mind agent, one model, and sensible defaults.
    """
    runtime_paths = activate_cli_runtime(path)
    target = runtime_paths.config_path
    env_path = runtime_paths.env_path

    # With --no-input an existing config.yaml is kept, but .env handling still
    # runs so a missing .env is recreated and hosted defaults are appended.
    keep_existing_config = False
    if target.exists() and not force and not print_config:
        print_literal("[yellow]Config file already exists:[/yellow] ", target)
        if no_input:
            console.print("Keeping existing config.yaml. Use --force to overwrite.")
            keep_existing_config = True
        elif not typer.confirm("Overwrite existing config file?"):
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(0)

    explicit_matrix_server, explicit_preset = _parse_config_init_flags(matrix_server, provider=provider)
    preserve_existing_matrix_env = (
        no_input
        and keep_existing_config
        and explicit_matrix_server is None
        and env_path.exists()
        and _kept_env_targets_custom_server(env_path)
    )
    wizard_io = _wizard_io()
    try:
        resolved = _resolve_config_init_selections(
            runtime_paths,
            explicit_matrix_server=explicit_matrix_server,
            explicit_preset=explicit_preset,
            force=force,
            print_config=print_config,
            no_input=no_input,
            preserve_existing_matrix_env=preserve_existing_matrix_env,
            io=wizard_io,
        )
    except ValueError as exc:
        print_literal("[red]Error:[/red] ", exc)
        raise typer.Exit(1) from None

    if print_config:
        content = _starter_config(
            runtime_paths,
            resolved.matrix,
            resolved.models.primary_preset,
            model_selection=resolved.models,
        )
        console.print(_yaml_syntax(content, line_numbers=False, word_wrap=False), soft_wrap=True)
        return

    try:
        env_changed = _write_starter_setup(
            runtime_paths,
            resolved.matrix,
            resolved.models.primary_preset,
            force=force,
            replace_env_file=resolved.replace_env_file,
            saved_key_assignment=resolved.saved_key_assignment,
            keep_existing_config=keep_existing_config,
            preserve_matrix_settings=preserve_existing_matrix_env,
            provider_api_key=resolved.provider_api_key,
            model_selection=resolved.models,
            ollama_host=((resolved.detection_runtime.env_value("OLLAMA_HOST") or "").strip() or None)
            if resolved.interactive_provider_wizard
            else None,
            owner_runtime=replace(runtime_paths, env_file_values={}) if resolved.replace_env_file else runtime_paths,
        )
    except ValueError as exc:
        print_literal("[red]Error:[/red] ", exc)
        raise typer.Exit(1) from None

    if resolved.interactive_wizard:
        print_setup_summary(resolved.models, io=wizard_io, matrix_label=resolved.matrix.summary_label)
    _print_config_init_next_steps(
        env_path,
        env_changed=env_changed,
        matrix_selection=resolved.matrix,
        model_selection=resolved.models,
    )


def _kept_env_targets_custom_server(env_path: Path) -> bool:
    """Return whether an existing `.env` targets a non-hosted Matrix server."""
    try:
        ensure_kept_env_compatible(hosted_matrix_selection(), env_path)
    except ValueError:
        return True
    return False


def _resolve_config_init_selections(
    runtime_paths: RuntimePaths,
    *,
    explicit_matrix_server: _MatrixServerPreset | None,
    explicit_preset: _ProviderPreset | None,
    force: bool,
    print_config: bool,
    no_input: bool,
    preserve_existing_matrix_env: bool,
    io: WizardIO,
) -> _ConfigInitSelection:
    """Resolve Matrix server, model provider, API key, and `.env` overwrite decision for `config init`."""
    interactive_terminal = not print_config and not no_input and terminal_is_interactive()
    can_prompt_provider = explicit_preset is None and not print_config and not no_input
    interactive_provider_wizard = can_prompt_provider and interactive_terminal
    prompt_matrix_server = interactive_terminal and (
        explicit_matrix_server == "self-hosted" or (explicit_matrix_server is None and explicit_preset is None)
    )
    interactive_wizard = interactive_provider_wizard or prompt_matrix_server
    saved_key_assignment = (
        _replacement_key_assignment(runtime_paths, force=force, no_input=no_input) if interactive_wizard else None
    )
    # Ignore .env during detection when the file will be replaced.
    detection_runtime = (
        replace(runtime_paths, env_file_values={}) if saved_key_assignment is not None else runtime_paths
    )

    if prompt_matrix_server:
        console.print(section("Matrix server"))
        matrix_selection = resolve_interactive_matrix_server(
            detection_runtime,
            io=io,
            explicit_preset=explicit_matrix_server,
        )
    elif explicit_matrix_server == "self-hosted":
        matrix_selection = unconfigured_self_hosted_matrix_selection()
    else:
        matrix_selection = hosted_matrix_selection()

    if interactive_wizard and saved_key_assignment is None and matrix_selection.configured:
        ensure_kept_env_compatible(matrix_selection, runtime_paths.env_path)

    if can_prompt_provider and not interactive_provider_wizard and matrix_selection.preset == "self-hosted":
        explicit_preset = prompt_provider_preset(select_fn=io.select)

    if not print_config and not interactive_wizard:
        saved_key_assignment = _replacement_key_assignment(runtime_paths, force=force, no_input=no_input)
        if saved_key_assignment is not None:
            detection_runtime = replace(runtime_paths, env_file_values={})
        elif not preserve_existing_matrix_env and matrix_selection.configured:
            ensure_kept_env_compatible(matrix_selection, runtime_paths.env_path)

    if interactive_provider_wizard:
        console.print(section("Model provider"))
        selection, provider_api_key = resolve_interactive_setup(
            detection_runtime,
            explicit_preset=None,
            interactive=True,
            for_config_init=True,
            io=io,
        )
    elif explicit_preset == "codex" and not print_config:
        selection, provider_api_key = resolve_interactive_setup(
            detection_runtime,
            explicit_preset=explicit_preset,
            interactive=False,
            for_config_init=True,
            io=io,
        )
    else:
        selection = default_model_selection(explicit_preset or "openai")
        provider_api_key = None

    return _ConfigInitSelection(
        matrix=matrix_selection,
        models=selection,
        provider_api_key=provider_api_key,
        replace_env_file=saved_key_assignment is not None,
        saved_key_assignment=saved_key_assignment,
        detection_runtime=detection_runtime,
        interactive_wizard=interactive_wizard,
        interactive_provider_wizard=interactive_provider_wizard,
    )


def create_first_run_config(
    runtime_paths: RuntimePaths,
    *,
    provider: str | None,
    interactive: bool,
    no_matrix: bool = False,
) -> None:
    """Write the starter config that `mindroom run` found missing, asking a terminal for what is still open.

    Without a terminal nothing is asked, so `provider` is required, Matrix defaults to `mindroom.chat`, and a missing
    key is skipped.
    """
    if provider is None:
        explicit_preset = None
    elif (explicit_preset := normalize_provider_preset(provider)) is None:
        msg = f"Invalid --provider value. Use: {_PROVIDER_CHOICES_TEXT}."
        raise ValueError(msg)
    wizard_io = _wizard_io()
    if no_matrix:
        print_literal("\nLet's create your API-only config at ", runtime_paths.config_path, ".")
        matrix_selection = unconfigured_self_hosted_matrix_selection()
    elif interactive:
        print_literal(
            "\n[bold]Welcome to MindRoom![/bold] Let's create your config at ",
            runtime_paths.config_path,
            ".",
        )
        console.print(section("Matrix server"))
        matrix_selection = resolve_interactive_matrix_server(runtime_paths, io=wizard_io)
    else:
        print_literal(
            "\n[bold]Welcome to MindRoom![/bold] Let's create your config at ",
            runtime_paths.config_path,
            " for MindRoom Chat (mindroom.chat).",
        )
        matrix_selection = hosted_matrix_selection()
    if not no_matrix:
        ensure_kept_env_compatible(matrix_selection, runtime_paths.env_path)

    console.print(section("Model provider"))
    selection, provider_api_key = resolve_interactive_setup(
        runtime_paths,
        explicit_preset=explicit_preset,
        interactive=interactive,
        io=wizard_io,
    )
    _write_starter_setup(
        runtime_paths,
        matrix_selection,
        selection.primary_preset,
        force=False,
        replace_env_file=False,
        generate_dashboard_key=False,  # `run` decides from its bind host and auth settings.
        provider_api_key=provider_api_key,
        model_selection=selection,
        ollama_host=((runtime_paths.env_value("OLLAMA_HOST") or "").strip() or None) if interactive else None,
    )
    print_setup_summary(selection, io=wizard_io, matrix_label=None if no_matrix else matrix_selection.summary_label)
    if not selection.ready and (setup := _PROVIDER_PRESETS[selection.primary_preset].setup) is not None:
        console.print("\nMindRoom keeps starting; your agents can answer once you:")
        print_literal("  ", selection.setup_hint or setup.first_run.format(env_path=runtime_paths.env_path))
        if not selection.uses_detected_ollama_models:
            _print_local_model_commands(selection.primary_preset)


def _starter_config(
    runtime_paths: RuntimePaths,
    matrix_selection: StarterMatrixSelection,
    selected_preset: _ProviderPreset,
    *,
    model_selection: StarterModelSelection | None = None,
    owner_runtime: RuntimePaths | None = None,
) -> str:
    """Return the rendered starter config, with owner placeholders filled from the configured or paired owner."""
    content = _full_template(
        selected_preset,
        matrix_selection=matrix_selection,
        model_selection=model_selection,
    )

    # `connect` can run before `config init`, and same-server re-init keeping `.env`
    # preserves a saved owner when the owner prompt is skipped. Cross-server kept `.env`
    # merges are refused earlier, and overwriting `.env` clears `owner_runtime.env_file_values`.
    owner_user_id = matrix_selection.owner_user_id or _config_init_owner_user_id(owner_runtime or runtime_paths)
    if owner_user_id:
        from mindroom.cli.owner import replace_owner_placeholders_in_text  # noqa: PLC0415

        content = replace_owner_placeholders_in_text(content, owner_user_id)
    return content


def _write_starter_setup(
    runtime_paths: RuntimePaths,
    matrix_selection: StarterMatrixSelection,
    selected_preset: _ProviderPreset,
    *,
    force: bool,
    replace_env_file: bool,
    saved_key_assignment: str | None = None,
    generate_dashboard_key: bool = True,
    keep_existing_config: bool = False,
    preserve_matrix_settings: bool = False,
    provider_api_key: str | None = None,
    model_selection: StarterModelSelection | None = None,
    ollama_host: str | None = None,
    owner_runtime: RuntimePaths | None = None,
) -> bool:
    """Write `.env`, the starter config, Mind workspace, and agent docs; return whether `.env` changed.

    `.env` comes first so a failed write leaves no config that would skip first-run setup next time.
    """
    if saved_key_assignment is None:
        saved_key_assignment = env_assignments(runtime_paths.env_path, CREDENTIALS_ENCRYPTION_KEY_ENV)
    target = runtime_paths.config_path
    storage_root = runtime_paths.storage_root
    content = _starter_config(
        runtime_paths,
        matrix_selection,
        selected_preset,
        model_selection=model_selection,
        owner_runtime=owner_runtime,
    )
    env_changed = _write_env_file(
        runtime_paths,
        matrix_selection,
        selected_preset,
        replace_existing=replace_env_file,
        saved_key_assignment=saved_key_assignment,
        generate_dashboard_key=generate_dashboard_key,
        preserve_matrix_settings=preserve_matrix_settings,
        provider_api_key=provider_api_key,
        model_selection=model_selection,
        ollama_host=ollama_host,
    )
    if not keep_existing_config:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    _ensure_mind_workspace(_default_mind_workspace(storage_root), config_path=target, force=force)

    created_doc = ensure_config_agent_docs(
        target.parent,
        config_path=target,
        storage_root=storage_root,
        force=force,
    )
    if created_doc is not None:
        console.print(f"[green]Agent docs created:[/green] {created_doc.name}")

    if keep_existing_config:
        print_literal("[green]Config unchanged:[/green] ", target)
    else:
        print_literal("[green]Config created:[/green] ", target)
    return env_changed


@config_app.command("show", rich_help_panel="Inspect")
def config_show(
    path: Path | None = CONFIG_PATH_OPTION,
    raw: bool = typer.Option(
        False,
        "--raw",
        "-r",
        help="Print plain file contents without syntax highlighting.",
    ),
) -> None:
    """Display the current config file with syntax highlighting."""
    process_env = _config_discovery_env(path)
    config_file = constants.find_config_path(process_env=process_env)

    if not config_file.exists():
        print_literal("[yellow]No config file found at:[/yellow] ", config_file)
        console.print("\nRun [cyan]mindroom config init[/cyan] to create one.")
        print_config_search_locations(process_env, title="\nSearch locations (first match wins):")
        raise typer.Exit(1)

    try:
        content = config_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        format_validation_errors(exc, config_path=config_file)
        raise typer.Exit(1) from None

    if raw:
        print(content, end="")
        return

    print_literal("[bold green]Config file:[/bold green] ", config_file, "\n")
    console.print(_yaml_syntax(content, line_numbers=True, word_wrap=True))


@config_app.command("edit", rich_help_panel="Create and edit")
def config_edit(
    path: Path | None = CONFIG_PATH_OPTION,
) -> None:
    """Open config.yaml in your default editor.

    Editor preference: $EDITOR -> $VISUAL -> nano -> vim -> vi.
    """
    config_file = constants.find_config_path(process_env=_config_discovery_env(path))

    if not config_file.exists():
        console.print("[yellow]No config file found.[/yellow]")
        console.print("\nRun [cyan]mindroom config init[/cyan] to create one first.")
        raise typer.Exit(1)

    editor = _get_editor()
    print_literal("[dim]Opening[/dim] ", f"{config_file} with {editor}...")

    try:
        editor_cmd = shlex.split(editor, posix=os.name != "nt")
    except ValueError:
        console.print("[red]Invalid editor command. Check $EDITOR/$VISUAL.[/red]")
        raise typer.Exit(1) from None

    if not editor_cmd:
        console.print("[red]Editor command is empty.[/red]")
        raise typer.Exit(1)

    try:
        subprocess.run([*editor_cmd, str(config_file)], check=True)
    except FileNotFoundError:
        print_literal("[red]Editor '[/red]", editor_cmd[0], "[red]' not found.[/red]")
        console.print("Set $EDITOR environment variable to your preferred editor.")
        raise typer.Exit(1) from None
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Editor exited with error code {e.returncode}[/red]")
        raise typer.Exit(e.returncode) from None


@config_app.command("validate", rich_help_panel="Inspect")
def config_validate(
    path: Path | None = typer.Option(  # noqa: B008
        None,
        "--path",
        "-p",
        help="Path to the configuration file to validate.",
    ),
) -> None:
    """Validate config.yaml and check for common issues.

    Parses the YAML config using Pydantic and reports errors in a friendly format.
    Also warns about provider API keys and settings a model leaves unset; a key saved in the dashboard counts as set.
    """
    runtime_paths = activate_cli_runtime(path)
    config_path = runtime_paths.config_path
    print_literal("Validating configuration: ", config_path, "\n")

    if not config_path.exists():
        print_literal("[red]Error:[/red] Configuration file not found: ", config_path)
        console.print("\nRun [cyan]mindroom config init[/cyan] to create one.")
        raise typer.Exit(1)

    from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES  # noqa: PLC0415
    from mindroom.tool_system.plugin_imports import PluginValidationError  # noqa: PLC0415

    try:
        config = load_config_quiet(runtime_paths=runtime_paths)
        automation_errors = automation_reference_issues(config, runtime_paths)
    except (*CONFIG_LOAD_USER_ERROR_TYPES, PluginValidationError) as exc:
        format_validation_errors(exc, config_path)
        raise typer.Exit(1) from None

    if automation_errors:
        console.print("[red]Issues found:[/red]")
        for error in automation_errors:
            print_literal("  ", error)
        raise typer.Exit(1)

    console.print("[green]Configuration is valid.[/green]\n")
    print_literal(f"  Agents: {len(config.agents)} (", ", ".join(config.agents.keys()) or "none", ")")
    print_literal(f"  Teams:  {len(config.teams)} (", ", ".join(config.teams.keys()) or "none", ")")
    print_literal(f"  Models: {len(config.models)} (", ", ".join(config.models.keys()) or "none", ")")
    rooms = config.get_all_configured_rooms()
    print_literal(f"  Rooms:  {len(rooms)} (", ", ".join(sorted(rooms)) or "none", ")")

    from mindroom.ai_policy_audit import audit_ai_policy, has_ai_policy  # noqa: PLC0415

    if has_ai_policy(config):
        report = audit_ai_policy(config, control_state_root=runtime_paths.control_state_root)
        for level, finding in report["findings"]:
            print_literal("[yellow]Warning:[/yellow] " if level == "warning" else "[dim]Info:[/dim] ", finding)

    # Check for missing API keys based on configured providers
    check_env_keys(config, runtime_paths=runtime_paths)


@config_app.command("ai-policy", rich_help_panel="Inspect")
def config_ai_policy(
    path: Path | None = CONFIG_PATH_OPTION,
    control_state_path: Annotated[
        Path | None,
        typer.Option(help="Control-state directory to read for reactive triggers, relative to the config."),
    ] = None,
    as_json: bool = typer.Option(False, "--json", help="Print the audit as JSON."),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if any active primary destination is blocked."),
    blocked_only: bool = typer.Option(False, "--blocked-only", help="Show blocked primaries and excluded fallbacks."),
) -> None:
    """Audit configured AI destinations offline."""
    from mindroom.ai_policy_audit import audit_ai_policy  # noqa: PLC0415
    from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES, Config  # noqa: PLC0415
    from mindroom.config.personal_agents import expand_personal_agents  # noqa: PLC0415
    from mindroom.config.yaml_includes import load_yaml_config_source  # noqa: PLC0415
    from mindroom.reactive_triggers.store import reactive_trigger_db_path  # noqa: PLC0415

    # This command never reads the provider environment file. Respect explicit process path settings.
    process_env = _config_discovery_env(path)
    config_path = constants.find_config_path(process_env=process_env)
    state = process_env.get(CONTROL_STATE_PATH_ENV, "").strip()
    storage = process_env.get("MINDROOM_STORAGE_PATH", "").strip()
    if control_state_path is not None or state:
        control_state_root = config_path.parent / (control_state_path or Path(state)).expanduser()
    else:
        control_state_root = Path(storage or config_path.parent / "mindroom_data").expanduser() / "control_state"
    try:
        data, _ = load_yaml_config_source(config_path)
        # Authored config only: don't read a runtime roster, load plugins, or resolve provider settings.
        expansion = expand_personal_agents(data, None)
        config = Config.model_validate(expansion.data)
        config.record_personal_agent_expansion(expansion.instances, expansion.call_templates, expansion.call_agents)
        report = audit_ai_policy(config, control_state_root=control_state_root, blocked_only=blocked_only)
    except (*CONFIG_LOAD_USER_ERROR_TYPES, ValueError):
        _err_console.print("[red]Could not load the config source.[/red] Run `mindroom config validate` for details.")
        raise typer.Exit(1) from None

    if unknown := sorted(expansion.call_templates.keys() - config.personal_agents.keys()):
        finding = f"calls.agents: roster not loaded; unverified instances: {', '.join(unknown)}"
        report["findings"].append(("warning", finding))
    if (
        config.triggers.is_reactive_active
        and not (control_state_path or state)
        and (config_path.parent / ".env").exists()
        and not reactive_trigger_db_path(control_state_root).exists()
    ):
        report["findings"].append(
            (
                "warning",
                "Reactive trigger state was not found at the default path. The audit did not read .env; "
                "if storage or control-state paths are configured there, pass --control-state-path.",
            ),
        )
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_ai_policy(report)
    if strict and report["blocked_primary_count"]:
        raise typer.Exit(1)


def _print_ai_policy(report: AIPolicyAuditReport) -> None:
    if not report["active"]:
        console.print("[dim]ai_policy is not configured; all AI destinations are allowed.[/dim]")
    for title, view in (("Accepted by purpose", report["by_purpose"]), ("Granted by tag", report["by_tag"])):
        console.print(f"[bold]{title}[/bold]")
        for key, values in view.items():
            print_literal("  ", f"{key}: {'any' if values == 'any' else ', '.join(values) or 'none'}")
    console.print("[bold]Active AI destinations[/bold]")
    for row in report["entries"]:
        label = f"{row['site']} ({row['purpose']})"
        if row["fallback_of"]:
            label += " fallback"
        tags = ", ".join(row["tags"]) or "none"
        print_literal(
            "  ",
            f"{label}: {row['destination']} — {row['provider']} / {row['host']} [{tags}] {row['verdict']}",
        )
    for level, finding in report["findings"]:
        print_literal("  ", f"{level}: {finding}")
    console.print("[bold]Ungoverned egress[/bold]")
    console.print("ai_policy covers MindRoom AI destinations; use egress_broker / OS firewalls for general egress.")
    for site, kind in report["ungoverned_egress"].items():
        print_literal("  ", f"{site} ({kind})")


@config_app.command("resolve", rich_help_panel="Inspect")
def config_resolve(
    path: Path | None = CONFIG_PATH_OPTION,
) -> None:
    """Print the fully merged config YAML with all !include tags resolved.

    Keys are sorted, so diffing the output before and after splitting a config
    into include files proves the split is equivalent to the monolith.
    """
    runtime_paths = activate_cli_runtime(path)
    config_path = runtime_paths.config_path

    if not config_path.exists():
        print_literal("[red]Error:[/red] Configuration file not found: ", config_path)
        console.print("\nRun [cyan]mindroom config init[/cyan] to create one.")
        raise typer.Exit(1)

    from mindroom import yaml_io  # noqa: PLC0415
    from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES  # noqa: PLC0415
    from mindroom.config.yaml_includes import load_yaml_config_source  # noqa: PLC0415

    try:
        data, _source_files = load_yaml_config_source(config_path)
    except CONFIG_LOAD_USER_ERROR_TYPES as exc:
        format_validation_errors(exc, config_path)
        raise typer.Exit(1) from None

    print(
        yaml_io.safe_dump(data, default_flow_style=False, sort_keys=True, allow_unicode=True),
        end="",
    )


@config_app.command("path", rich_help_panel="Inspect")
def config_path_cmd(
    path: Path | None = CONFIG_PATH_OPTION,
) -> None:
    """Show the resolved config file path and search locations."""
    process_env = _config_discovery_env(path)
    resolved = constants.find_config_path(process_env=process_env)
    exists = resolved.exists()
    status = "[green]exists[/green]" if exists else "[red]not found[/red]"
    print_literal("Resolved config path: ", resolved, f" ({status})")

    print_config_search_locations(process_env, title="\nSearch locations (first match wins):")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _call_quietly[T](call: Callable[[], T]) -> T:
    """Call one config loader or check while temporarily suppressing structlog output below warnings.

    structlog's default PrintLogger bypasses stdlib log levels, so we
    route it through stdlib with the root level at WARNING for the
    duration of the call then restore the default so later callers
    (e.g. the bot) can configure structlog themselves.
    """
    import structlog  # noqa: PLC0415

    from mindroom.logging_config import configure_default_logging, uses_default_logging  # noqa: PLC0415

    was_default = uses_default_logging()
    if was_default:
        logging.basicConfig(format="%(message)s", level=logging.WARNING)
        structlog.configure(
            wrapper_class=structlog.stdlib.BoundLogger,
            logger_factory=structlog.stdlib.LoggerFactory(),
        )
    try:
        return call()
    finally:
        if was_default:
            configure_default_logging()


def load_config_quiet(
    runtime_paths: RuntimePaths,
    *,
    tolerate_plugin_load_errors: bool = False,
) -> Config:
    """Load config while temporarily suppressing structlog output."""
    from mindroom.config.runtime import load_config  # noqa: PLC0415

    return _call_quietly(
        lambda: load_config(
            runtime_paths,
            tolerate_plugin_load_errors=tolerate_plugin_load_errors,
        ),
    )


def automation_reference_issues(config: Config, runtime_paths: RuntimePaths) -> list[str]:
    """Return why `config validate` rejects a loaded config: automations no loaded plugin provides or two register."""
    from mindroom.automations.registry import automation_reference_errors  # noqa: PLC0415
    from mindroom.tool_system.plugins import ConfigPlugins, dispose_plugins, prepare_plugins  # noqa: PLC0415

    def check() -> list[str]:
        generation = prepare_plugins(config, runtime_paths)
        try:
            automations = ConfigPlugins.of(generation, config, runtime_paths).hooks.automations
        finally:
            dispose_plugins(generation)
        return automation_reference_errors(config, automations)

    return _call_quietly(check)


@config_app.command("use-local-model", rich_help_panel="Create and edit")
def config_use_local_model(
    model: str = typer.Option(..., help="Model ID served by the local inference engine."),
    base_url: str = typer.Option(..., help="OpenAI-compatible local server URL."),
    api_key: str = typer.Option(LOCAL_OPENAI_API_KEY_DEFAULT, help="Local server authentication key."),
    path: Path | None = CONFIG_PATH_OPTION,
) -> None:
    """Make a local model the default, keeping agents' explicit model choices.

    A backup is saved before replacing YAML. Configurations composed with
    !include must be edited in their authored source files instead.
    """
    # Keep YAML parsing and config validation out of the CLI help startup path.
    import yaml  # noqa: PLC0415

    from mindroom.cli.local_model_config import apply_local_model  # noqa: PLC0415
    from mindroom.config.main import config_validation_summary  # noqa: PLC0415

    runtime = activate_cli_runtime(path)
    try:
        apply_local_model(model=model, base_url=base_url, api_key=api_key, runtime=runtime)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        print_literal("[red]Local model configuration failed:[/red] ", config_validation_summary(exc))
        raise typer.Exit(1) from None
    console.print("[green]Default model now runs locally.[/green] Explicitly selected agent models were kept.")


class _MissingEnvVariable(NamedTuple):
    """An environment variable that some models of one route, as ``provider_route`` names it, read but no one sets."""

    route: str
    env_key: str
    model_names: tuple[str, ...]

    @property
    def message(self) -> str:
        """Return the warning `config validate` and `doctor` print for this variable."""
        return f"{self.route}: Set {self.env_key} (models: {', '.join(self.model_names)})"


def _model_sets(model: ModelConfig, *settings: str) -> bool:
    """Return whether the model's ``extra_kwargs``, or the ``client_params`` every client merges last, set a setting."""
    extra_kwargs = model.extra_kwargs or {}
    client_params = extra_kwargs.get("client_params") or {}
    return any(extra_kwargs.get(setting) or client_params.get(setting) for setting in settings)


def _variables_a_model_reads(route: str, model: ModelConfig, *, has_key: bool) -> list[tuple[str, ...]]:
    """Return, for each value the model leaves to the environment, the variables any one of which supplies it.

    A warning names the first variable of each group.
    """
    if route == "bedrock_claude":
        if _model_sets(model, "aws_region", "aws_profile"):
            return []
        return [
            (
                AWS_ENV_BY_KEY["region"],
                AWS_ENV_BY_KEY["default_region"],
                AWS_ENV_BY_KEY["profile"],
            ),
        ]
    if route == "azure":
        variables: list[tuple[str, ...]] = [] if has_key else [(AZURE_OPENAI_ENV_BY_KEY["api_key"],)]
        if not _model_sets(model, "azure_endpoint", "base_url"):
            variables.append((AZURE_OPENAI_ENV_BY_KEY["endpoint"],))
        return variables
    if route == "vertexai_claude":
        return [
            (env_key,) for setting, env_key in VERTEXAI_CLAUDE_ENV_BY_KEY.items() if not _model_sets(model, setting)
        ]
    env_key = constants.env_key_for_provider(route)
    return [(env_key,)] if env_key and not has_key else []


def find_missing_env_variables(config: Config, runtime_paths: RuntimePaths) -> list[_MissingEnvVariable]:
    """Return each environment variable a model reads for a value that neither the model nor the environment sets.

    A model has a key when it has one of its own or the credential store holds its route's shared key, as the
    dashboard's missing-key check asks; that check needs nothing for an Ollama model, which without a server of its own
    reaches the local one.
    """
    # The credential modules open the credential store, which CLI startup must not import.
    from mindroom.providers.credentials import (  # noqa: PLC0415
        missing_model_api_key_provider,
        model_with_dashboard_key,
        unset_api_key_variable,
    )

    missing: dict[tuple[str, str], list[str]] = {}
    for name, model in config.models.items():
        route = provider_route(model.provider)
        try:
            has_key = missing_model_api_key_provider(config, runtime_paths, name) is None
            # A key written as ``${NAME}`` reads that variable instead of the route's.
            variable = unset_api_key_variable(model_with_dashboard_key(name, model, runtime_paths), runtime_paths)
        except (OSError, ValueError):
            # Without the credential store, the model's stored values are unknown, so it needs its route's variable.
            has_key, variable = False, None
        if variable:
            missing.setdefault((route, variable), []).append(name)
        for variables in _variables_a_model_reads(route, model, has_key=has_key):
            if runtime_paths.first_env_value(variables) is None:
                missing.setdefault((route, variables[0]), []).append(name)
    return [
        _MissingEnvVariable(route, env_key, tuple(model_names))
        for (route, env_key), model_names in sorted(missing.items())
    ]


def _parse_config_init_flags(
    matrix_server: str | None,
    *,
    provider: str | None,
) -> tuple[_MatrixServerPreset | None, _ProviderPreset | None]:
    """Validate and normalize optional `--matrix-server` and `--provider` flags for config init."""
    selected_matrix_server: _MatrixServerPreset | None = None
    if matrix_server is not None:
        selected_matrix_server = _normalize_matrix_server_preset(matrix_server)
        if selected_matrix_server is None:
            console.print(f"[red]Invalid --matrix-server value.[/red] Use: {_MATRIX_SERVER_CHOICES_TEXT}.")
            raise typer.Exit(1)
    provider_preset = normalize_provider_preset(provider) if provider else None
    if provider and provider_preset is None:
        console.print(f"[red]Invalid --provider value.[/red] Use: {_PROVIDER_CHOICES_TEXT}.")
        raise typer.Exit(1)
    return selected_matrix_server, provider_preset


def _normalize_matrix_server_preset(matrix_server: str) -> _MatrixServerPreset | None:
    """Normalize Matrix server presets used by config init."""
    value = matrix_server.strip().lower()
    if value == "self-hosted":
        return "self-hosted"
    if value == "mindroom.chat":
        return "mindroom.chat"
    return None


def check_env_keys(config: Config, runtime_paths: RuntimePaths) -> None:
    """Warn about missing environment variables for configured providers."""
    missing = find_missing_env_variables(config, runtime_paths)
    if missing:
        console.print("\n[yellow]Warning:[/yellow] Missing environment variables:\n")
        for variable in missing:
            print_literal("  [yellow]*[/yellow] ", variable.message)
        console.print("\nYou can set these in a .env file or export them in your shell.")


def _model_config_dict(model_preset: ModelPreset, *, claude_cli_path: str | None = None) -> dict[str, Any]:
    """Build the YAML-serializable mapping for one generated model entry."""
    data: dict[str, Any] = dict(model_preset.to_config_dict())
    extra_kwargs: dict[str, Any] = {}
    if model_preset.provider == "llama_cpp":
        extra_kwargs["api_key"] = LOCAL_OPENAI_API_KEY_DEFAULT
        extra_kwargs["base_url"] = LLAMA_CPP_BASE_URL_DEFAULT
    if model_preset.provider == "ollama" and model_preset.context_window is not None:
        # Ollama loads a model with its own, often small, context unless the request sets one, so ask for the window.
        extra_kwargs["options"] = {"num_ctx": model_preset.context_window}
    if model_preset.provider == "claude_code" and claude_cli_path:
        extra_kwargs["cli_path"] = claude_cli_path
    if isinstance(preset_extra := data.get("extra_kwargs"), dict):
        extra_kwargs.update(preset_extra)
    if extra_kwargs:
        data["extra_kwargs"] = extra_kwargs
    return data


def _models_template_block(selection: StarterModelSelection) -> str:
    """Render the indented YAML entries under `models:` via MindRoom's safe YAML dumper."""
    from mindroom import yaml_io  # noqa: PLC0415

    models: dict[str, dict[str, Any]] = {
        "default": _model_config_dict(selection.default_model, claude_cli_path=selection.claude_cli_path),
    }
    for name, model_preset in selection.additional_models:
        models[name] = _model_config_dict(model_preset, claude_cli_path=selection.claude_cli_path)
    dumped = yaml_io.safe_dump(models, default_flow_style=False, sort_keys=False, allow_unicode=True)
    return textwrap.indent(dumped.rstrip("\n"), "  ")


def _commented_model_options_template_block(provider_preset: _ProviderPreset | None) -> str:
    """Render commented model alternatives for the selected provider preset."""
    alternatives = CONFIG_INIT_MODEL_ALTERNATIVES.get(provider_preset) if provider_preset else None
    if not alternatives:
        return ""

    lines = [
        "",
        "  # Other model options for this provider:",
    ]
    for name, model_preset in alternatives:
        lines.extend(
            [
                f"  # {name}:",
                f"  #   provider: {model_preset.provider}",
                f"  #   id: {model_preset.id}",
            ],
        )
        if model_preset.context_window is not None:
            lines.append(f"  #   context_window: {model_preset.context_window}")
    return "\n".join(lines)


def _full_template(
    provider_preset: _ProviderPreset,
    *,
    matrix_selection: StarterMatrixSelection,
    model_selection: StarterModelSelection | None = None,
) -> str:
    """Return a provider-aware starter config.

    `config init` intentionally generates the shared single-user starter model.
    Requester-private agents remain an opt-in advanced config surface.
    """
    selection = model_selection or default_model_selection(provider_preset)
    models_block = _models_template_block(selection)
    commented_model_options_block = _commented_model_options_template_block(selection.commented_alternatives_preset)
    helper_model = selection.helper_model
    router_model = helper_model or "default"
    thread_summary_model_block = f"\n  thread_summary_model: {helper_model}" if helper_model else ""

    if matrix_selection.uses_provisioning:
        mindroom_user_block = ""
    else:
        mindroom_user_block = textwrap.dedent("""\

            # Set username before first run; once created, it cannot be changed.
            # You can still change display_name later.
            mindroom_user:
              username: mindroom_user
              display_name: MindRoomUser
        """)

    if matrix_selection.is_hosted:
        admin_comment = "# MindRoom Chat pairing writes the paired owner's Matrix user ID here."
    elif matrix_selection.uses_provisioning:
        admin_comment = "# Pairing writes the paired owner's Matrix user ID here."
    elif matrix_selection.owner_user_id:
        admin_comment = "# Owner Matrix user ID."
    else:
        admin_comment = '# Replace with your Matrix user ID (e.g. "@alice:example.com").'

    return f"""\
# MindRoom Configuration
# Generated by: mindroom config init
# Docs: https://docs.mindroom.chat/

models:
{models_block}{commented_model_options_block}

agents:
  mind:
    display_name: Mind
    role: Personal assistant with persistent file-based identity and memory
    model: default
    include_default_tools: false
    memory_backend: file
    rooms:
      - personal
    accept_invites: true
    access:
      current_room_members: false
      members_of_rooms:
        - personal
      users: []
    context_files:
      - SOUL.md
      - AGENTS.md
      - USER.md
      - IDENTITY.md
      - TOOLS.md
      - HEARTBEAT.md
    tools:
      - shell
      - coding
      - memory
      - scheduler
      - update_awareness
      - matrix_message
      - name: todo
        defer: true
      - name: temporary_secrets
        defer: true
      - name: egress_credentials
        defer: true
      - name: config_manager
        defer: true
      - name: duckduckgo
        defer: true
      - name: website
        defer: true
      - name: browser
        defer: true
      - name: matrix_room
        defer: true
      - name: thread_model
        defer: true
      - name: thread_tags
        defer: true
      - name: thread_links
        defer: true
      - name: thread_summary
        defer: true
      - name: thread_resolution
        defer: true
      - name: thread_snooze
        defer: true
      - name: personal_status
        defer: true
      - name: compact_context
        defer: true
      - name: triggers
        defer: true
      - name: callback_manager
        defer: true
      - name: chat_ui
        defer: true
        overrides:
          enable_show_canvas: true
      - name: usage_stats
        defer: true
      - name: script
        defer: true
      - name: workflow
        defer: true
      - name: report_publishing
        defer: true
      - name: matrix_user
        defer: true
    delegate_to:
      - mind
    skill_learning:
      enabled: true
    automations:
      - prompt_curation
      - dreaming
    skills:
      - mindroom-docs
    instructions:
      - You wake up fresh each session with no memory of previous conversations. Your context files are already loaded into your system prompt.
      - Important long-term context is persisted by the configured MindRoom memory backend. If something must be preserved exactly, write or update the relevant file directly.
      - MEMORY.md is curated long-term memory; daily files are short-lived notes and logs.
      - Ask before external or destructive actions.
      - Before answering prior-history questions, use memory(action='search', ...) first.
      - When helping with MindRoom setup, follow AGENTS.md and check the live state — don't guess.
      - Meet the user at their technical level. If they ask you to configure something, do it; skip YAML or shell details unless they ask.

router:
  model: {router_model}
{mindroom_user_block}
administrators:
  {admin_comment}
  - {constants.OWNER_MATRIX_USER_ID_PLACEHOLDER}
room_defaults:
  join_policy: invite
  listed: false
  invite_users:
    - {constants.OWNER_MATRIX_USER_ID_PLACEHOLDER}
  admins:
    - {constants.OWNER_MATRIX_USER_ID_PLACEHOLDER}

rooms:
  personal:
    # Also the room's topic, so creating it needs no model call.
    description: Your private room with Mind, who remembers across sessions 🧠

matrix_space:
  enabled: true
  name: MindRoom
  # Space members can see linked personal room IDs, but this does not grant message access.
  include_personal_rooms: true

# File-based memory requires no external LLM.
memory:
  backend: file
  embedder:
    provider: sentence_transformers
    config:
      model: {SENTENCE_TRANSFORMERS_DEFAULT}
  search:
    mode: semantic
    include:
      - memory/**/*.md
    include_entrypoint: false
  auto_flush:
    enabled: true

authorization:
  config_command_enabled: false

tool_approval:
  rules:
    - match: thread_resolution
      arguments:
        action: resolve
      action: require_approval
    # Ask before config_manager changes the configuration; its inspect and validate calls never ask.
    - match: manage_config
      action: require_approval
    - match: manage_agent
      action: require_approval
    - match: manage_team
      action: require_approval
    # Ask before acting as the user on Matrix.
    - match: matrix_user_write
      action: require_approval
    # Ask before publishing a workspace report or static site to a public link.
    - match: publish_report
      action: require_approval

defaults:
  # Execution tools (shell, filesystem, docker) run directly in the
  # MindRoom process. For isolation, run them in a sandboxed worker instead:
  # deploy the sandbox runner (Docker Compose or Kubernetes) and remove this
  # line — or replace [] with the tools to route, e.g. [shell, filesystem].
  # See https://docs.mindroom.chat/deployment/sandbox-proxy/
  worker_tools: []
  # Lets the shell run in the MindRoom process while it has no worker.
  allow_shell_without_worker: true
  tools:
    - scheduler
    - update_awareness
  markdown: true{thread_summary_model_block}
  compaction:
    enabled: true
"""


def _env_template(
    matrix_selection: StarterMatrixSelection,
    provider_preset: _ProviderPreset,
    storage_root: Path,
    provider_api_key: str | None = None,
    *,
    generate_dashboard_key: bool,
    credential_key_assignment: str,
    model_selection: StarterModelSelection | None = None,
    ollama_host: str | None = None,
) -> str:
    """Return a starter .env file, with a random dashboard key if requested."""
    api_key_line = f"MINDROOM_API_KEY={_new_dashboard_api_key()}" if generate_dashboard_key else "# MINDROOM_API_KEY="
    matrix_block = render_matrix_env_block(matrix_selection)

    provider_lines_text = _provider_env_template(
        provider_preset,
        provider_api_key,
        model_selection=model_selection,
        ollama_host=ollama_host,
    )
    storage_root_block = (
        "# Runtime storage root for canonical agent state, sessions, logs, and credentials\n"
        f"MINDROOM_STORAGE_PATH={storage_root.expanduser().resolve()}\n\n"
    )

    return f"""\
{matrix_block}

{storage_root_block}{provider_lines_text}

# Dashboard API key — protects the /api/* dashboard endpoints.
# The bundled dashboard's login page asks for it; API clients send `Authorization: Bearer <key>`.
# Set it empty (MINDROOM_API_KEY=) to allow open access; `mindroom run` listens on
# every interface by default, so do that only with `--api-host 127.0.0.1`.
{api_key_line}

# Key for stored credentials; back it up and do not change it.
{credential_key_assignment}

# OpenAI-compatible API authentication (separate from dashboard auth)
# OPENAI_COMPAT_API_KEYS=sk-my-secret-key
# OPENAI_COMPAT_ALLOW_UNAUTHENTICATED=true

# MindRoom port (default 8765)
# MINDROOM_PORT=8765
"""


# Where `mindroom run`, and so the login service, serves the dashboard API unless told otherwise.
DEFAULT_API_HOST = "0.0.0.0"  # noqa: S104
DEFAULT_API_PORT = 8765


def warn_dashboard_without_key(address: str, env_path: Path, remedy_tail: str) -> None:
    """Warn that anyone who can reach the dashboard API at ``address`` can administer MindRoom.

    The advice to set the key in ``env_path`` ends with ``remedy_tail``, fixed Rich markup.
    """
    print_literal(
        "[yellow]Warning:[/yellow] The dashboard API listens on ",
        address,
        " without MINDROOM_API_KEY, so anyone who can reach that address can administer MindRoom.",
    )
    print_literal("  Set MINDROOM_API_KEY in ", env_path, remedy_tail)


def ensure_dashboard_api_key(
    runtime_paths: constants.RuntimePaths,
    *,
    dashboard_has_credential: bool,
    non_loopback: bool,
) -> bool:
    """Generate a key for an exposed dashboard or dedicated workers; return whether to reload `.env`."""
    from mindroom.config.worker_backend import worker_backend_kind  # noqa: PLC0415

    if dashboard_has_credential:
        return False
    # Helm's opt-out only removes the non-loopback requirement, not the dedicated-worker check.
    require_persistence = non_loopback and not runtime_paths.env_flag(ALLOW_UNAUTHENTICATED_DASHBOARD_ENV)
    if not require_persistence and not worker_backend_kind(runtime_paths).dedicated:
        return False

    env_path = runtime_paths.env_path
    try:
        if not _should_write_dashboard_key(runtime_paths):
            return False
        written = _append_missing_env_defaults(
            env_path,
            (("MINDROOM_API_KEY", _new_dashboard_api_key()),),
            title="Dashboard API key protecting /api/*; the dashboard login page asks for it",
        )
    except (OSError, ValueError) as exc:
        if require_persistence:
            msg = (
                f"Cannot start the dashboard on a non-loopback address: could not write MINDROOM_API_KEY to {env_path} "
                f"({exc}). Make .env and its directory writable for a standalone config, "
                "set MINDROOM_API_KEY in the process environment or install a bundle that sets it, "
                "bind with --api-host 127.0.0.1, or set 'MINDROOM_API_KEY=' in .env to explicitly opt out."
            )
            raise ValueError(msg) from exc
        _warn_worker_dashboard_key_not_written(env_path, str(exc))
        return False
    if written:
        print_literal(
            "[green]Generated MINDROOM_API_KEY in[/green] ",
            env_path,
            "; use this key to sign in to the dashboard.",
        )
    return True


def _should_write_dashboard_key(runtime_paths: constants.RuntimePaths) -> bool:
    """Honor explicit `.env` opt-outs and refuse to replace unresolved references or mutate installed bundles."""
    from mindroom.config.bundle import is_in_installed_bundle  # noqa: PLC0415

    env_path = runtime_paths.env_path
    if "MINDROOM_API_KEY" in runtime_paths.env_file_values:
        from dotenv import dotenv_values  # noqa: PLC0415

        # Compose can export a blank when the variable is unset on the host. Only the .env assignment opts out.
        raw_key = dotenv_values(env_path, interpolate=False, encoding="utf-8-sig").get("MINDROOM_API_KEY")
        if raw_key and raw_key.strip():
            msg = "MINDROOM_API_KEY resolves to an empty key"
            raise ValueError(msg)
        return False
    if is_in_installed_bundle(env_path.parent):
        msg = "it belongs to an installed config bundle"
        raise ValueError(msg)
    return True


def _warn_worker_dashboard_key_not_written(env_path: Path, reason: str) -> None:
    """Warn instead of failing the worker-only key check; minimal mode names the missing key."""
    print_literal(
        "[yellow]Warning:[/yellow] Dedicated workers can reach the dashboard API without MINDROOM_API_KEY, and ",
        f"{env_path} could not be updated: {reason}",
    )


def _new_dashboard_api_key() -> str:
    """Return a random MINDROOM_API_KEY for a new or kept `.env`."""
    return secrets.token_urlsafe(32)


def _ollama_env_template(*, uses_detected_models: bool, ollama_host: str | None) -> str:
    header = f"# Ollama local model server\nOLLAMA_HOST={ollama_host or OLLAMA_HOST_DEFAULT}"
    if uses_detected_models:
        return header
    return (
        f"{header}\n\n# Pull the starter local models before running MindRoom:\n"
        f"# ollama pull {OLLAMA_GEMMA}\n# ollama pull {OLLAMA_QWEN}"
    )


def _provider_env_template(  # noqa: C901, PLR0911
    provider_preset: _ProviderPreset,
    provider_api_key: str | None,
    *,
    model_selection: StarterModelSelection | None = None,
    ollama_host: str | None = None,
) -> str:
    """Return the provider-specific section of the starter .env file.

    Without a `provider_api_key` typed at first run, the preset's key is an uncommented placeholder to edit.
    """
    combined = model_selection is not None and model_selection.combined_claude_codex
    if combined or provider_preset == "codex":
        codex = textwrap.dedent(f"""\
        # Codex ChatGPT authentication
        # Start MindRoom, then open {CODEX_CONNECTION_GUIDANCE}.
        # Optional host fallback: run `codex login` as the user that runs MindRoom.
        # CODEX_HOME changes where MindRoom looks for the host CLI login (default: ~/.codex).
        # CODEX_HOME=~/.codex
        """).rstrip()
        return (
            f"# Claude Code: `claude auth login` (MindRoom needs no key and reads no Claude credential).\n\n{codex}"
            if combined
            else codex
        )

    if provider_preset == "claude_code":
        return textwrap.dedent("""\
        # Claude subscription through Claude Code
        # Run `claude auth login` as the user that runs MindRoom before starting it.
        # Claude Code keeps the sign-in; MindRoom needs no key and reads no Claude credential.
        """).rstrip()

    if provider_preset == "github_copilot":
        return textwrap.dedent("""\
        # GitHub Copilot authentication
        # Run `copilot login` as the user that runs MindRoom before starting it,
        # or set COPILOT_GITHUB_TOKEN below (a signed-in `gh` CLI with Copilot access also works).
        # MindRoom installs `mindroom[github_copilot]` automatically on first use when auto-install is enabled.
        # COPILOT_GITHUB_TOKEN=
        """).rstrip()

    if provider_preset == "kimi":
        return textwrap.dedent("""\
        # Kimi Code CLI OAuth authentication
        # Run `kimi` and `/login` before starting MindRoom.
        # MindRoom reads OAuth tokens from ~/.kimi-code/credentials/kimi-code.json by default.
        # KIMI_CODE_HOME=~/.kimi-code
        """).rstrip()

    if provider_preset == "vertexai_claude":
        return textwrap.dedent(f"""\
        # Vertex AI Claude configuration
        {VERTEXAI_CLAUDE_ENV_BY_KEY["project_id"]}={ENV_TEMPLATE_PLACEHOLDERS[VERTEXAI_CLAUDE_ENV_BY_KEY["project_id"]]}
        {VERTEXAI_CLAUDE_ENV_BY_KEY["region"]}=global

        # Authenticate with Google Application Default Credentials before running:
        # gcloud auth application-default login
        # or set GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
        """).rstrip()

    if provider_preset == "azure":
        return textwrap.dedent(f"""\
        # Azure OpenAI configuration
        {AZURE_OPENAI_ENV_BY_KEY["api_key"]}={ENV_TEMPLATE_PLACEHOLDERS[AZURE_OPENAI_ENV_BY_KEY["api_key"]]}
        {AZURE_OPENAI_ENV_BY_KEY["endpoint"]}={ENV_TEMPLATE_PLACEHOLDERS[AZURE_OPENAI_ENV_BY_KEY["endpoint"]]}

        # Optional: override the default Azure OpenAI API version.
        # {AZURE_OPENAI_ENV_BY_KEY["api_version"]}={AZURE_OPENAI_API_VERSION_DEFAULT}

        # In config.yaml, set models.default.id to your Azure OpenAI deployment name.
        """).rstrip()

    if provider_preset == "bedrock_claude":
        return textwrap.dedent("""\
        # Amazon Bedrock Claude configuration
        AWS_REGION=us-east-1

        # Use standard AWS credential resolution.
        # Static credentials are supported through .env:
        # AWS_ACCESS_KEY_ID=your-access-key-id
        # AWS_SECRET_ACCESS_KEY=your-secret-access-key
        # AWS_SESSION_TOKEN=your-session-token
        #
        # Or use a local AWS profile / IAM role:
        # AWS_PROFILE=your-profile
        """).rstrip()

    if provider_preset == "ollama":
        return _ollama_env_template(
            uses_detected_models=bool(model_selection and model_selection.uses_detected_ollama_models),
            ollama_host=ollama_host,
        )

    if provider_preset == "llama_cpp":
        return textwrap.dedent(f"""\
        # llama.cpp OpenAI-compatible local server
        OPENAI_BASE_URL={LLAMA_CPP_BASE_URL_DEFAULT}
        OPENAI_API_KEY={LOCAL_OPENAI_API_KEY_DEFAULT}

        # Start llama.cpp with one of the configured local models before running MindRoom.
        # {llama_cpp_server_command(LLAMA_CPP_GEMMA)}
        # {llama_cpp_server_command(LLAMA_CPP_QWEN)}
        """).rstrip()

    required_env_key = preset_api_key_env(provider_preset)
    provider_lines: list[str] = ["# AI provider API keys (set the uncommented keys for this preset)"]
    for env_key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        if env_key == required_env_key:
            provider_lines.append(f"{env_key}={provider_api_key or ENV_TEMPLATE_PLACEHOLDERS[env_key]}")
        else:
            provider_lines.append(f"# {env_key}={ENV_TEMPLATE_PLACEHOLDERS[env_key]}")
    return "\n".join(provider_lines)
