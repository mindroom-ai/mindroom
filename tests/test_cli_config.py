"""Tests for CLI config subcommands, run-command error handling, and doctor."""

from __future__ import annotations

import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, get_args
from unittest.mock import DEFAULT, AsyncMock, Mock, patch

import httpx
import httpx2
import pytest
import structlog
import typer
import yaml
from dotenv import dotenv_values
from google.auth.exceptions import DefaultCredentialsError
from google.oauth2.credentials import Credentials as GoogleCredentials
from typer.testing import CliRunner

import mindroom.cli.connect as cli_connect
import mindroom.constants as constants_module
import mindroom.workspaces as workspaces_module
from mindroom.agents import ensure_default_agent_workspaces
from mindroom.approval.tool_approval import evaluate_tool_approval
from mindroom.cli import config as config_cli
from mindroom.cli import setup_detection
from mindroom.cli.agent_docs import ensure_config_agent_docs
from mindroom.cli.config import activate_cli_runtime
from mindroom.cli.doctor import _check_memory_llm, _validate_vertexai_claude_connection
from mindroom.cli.main import (
    _CONNECT_ALREADY_CONNECTED_EXIT_CODE,
    _load_active_config_or_exit,
    _threads_export,
    app,
)
from mindroom.cli.main import main as cli_main
from mindroom.cli.service import _shell_service_keys
from mindroom.cli.setup_detection import detect_single_provider
from mindroom.cli.setup_wizard import PROVIDER_PRESETS, ProviderPreset, default_model_selection
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import OWNER_MATRIX_USER_ID_ENV, OWNER_MATRIX_USER_ID_PLACEHOLDER, resolve_runtime_paths
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.manager import decode_credentials_encryption_key, get_runtime_shared_credentials_manager
from mindroom.error_handling import AvatarGenerationError, AvatarSyncError
from mindroom.event_journal.opening import EventJournalBindingError
from mindroom.logging_config import configure_default_logging, uses_default_logging
from mindroom.matrix.health import MSC4186_UNSTABLE_FEATURE
from mindroom.matrix.state import MatrixAccount, MatrixState
from mindroom.model_defaults import (
    _LOCAL_QWEN_CONTEXT_WINDOW,
    _LOCAL_QWEN_PRESET_NAME,
    _OPENAI_GPT_LUNA,
    _OPENAI_GPT_SOL,
    CONFIG_INIT_MODEL_PRESETS,
    LLAMA_CPP_GEMMA,
    LLAMA_CPP_QWEN,
    OLLAMA_GEMMA,
    OLLAMA_QWEN,
    llama_cpp_server_command,
)
from mindroom.providers import credentials as provider_credentials
from mindroom.providers.credentials import missing_model_api_key_provider
from mindroom.providers.github_copilot.token import configured_copilot_token
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.ollama.adapter import build_provider as build_ollama_provider
from mindroom.providers.openai.codex_auth import shared_codex_home, write_codex_auth
from mindroom.services.config import InstallResult, ServiceManager, ServiceStatus
from mindroom.startup_errors import MatrixSessionPoisonedError, PermanentStartupError
from mindroom.thread_export.models import ThreadExportRoom, ThreadExportStats, failure_for_room, failure_for_target
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.matrix_state_helpers import save_matrix_state
from tests.providers.golden_support import httpx2_transport, streamed_reply
from tests.providers.openai_family_support import unsigned_jwt
from tests.support.common import normalize_console_output
from tests.support.config_reload import load_config_yaml

if TYPE_CHECKING:
    from collections.abc import Callable

    from click.testing import Result

pytestmark = pytest.mark.usefixtures("wide_cli_consoles")

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clear_runtime_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINDROOM_CONFIG_PATH", raising=False)
    monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)
    monkeypatch.delenv("MINDROOM_API_KEY", raising=False)


def _runtime_path_env(config_path: Path, *, storage_path: Path | None = None) -> dict[str, str]:
    env = {"MINDROOM_CONFIG_PATH": str(config_path.resolve())}
    if storage_path is not None:
        env["MINDROOM_STORAGE_PATH"] = str(storage_path.resolve())
    return env


def _invoke_with_runtime(
    args: list[str],
    config_path: Path,
    *,
    storage_path: Path | None = None,
    env: dict[str, str] | None = None,
    **kwargs: object,
) -> object:
    command_env = _runtime_path_env(config_path, storage_path=storage_path)
    if env:
        command_env.update(env)
    return cast("object", runner.invoke(app, args, env=command_env, **kwargs))


def _write_minimal_runtime_config(path: Path) -> None:
    path.write_text(
        "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
        "agents:\n  general:\n    display_name: General Agent\n    model: default\n"
        "router:\n  model: default\n"
        "matrix_space:\n  enabled: false\n",
        encoding="utf-8",
    )


def test_cli_console_renders_without_ansi_escapes(capsys: pytest.CaptureFixture[str]) -> None:
    """The root conftest must keep the import-time CLI console plain in any shell."""
    config_cli.console.print("[bold red]MindRoom Doctor[/bold red]")

    captured = capsys.readouterr().out
    assert "\x1b" not in captured
    assert "MindRoom Doctor" in captured


def test_cli_import_keeps_help_path_runtime_modules_lazy() -> None:
    """Importing the CLI should not preload runtime config/history dependencies."""
    blocked_modules = [
        "mindroom.config.main",
        "mindroom.history",
        "mindroom.history.runtime",
        "mindroom.session_storage.agent_storage",
        "agno",
        "sqlalchemy",
        "agno.db.sqlite.async_sqlite",
    ]
    script = (
        "import json\n"
        "import sys\n"
        "import mindroom.cli.main\n"
        f"blocked_modules = {blocked_modules!r}\n"
        "print(json.dumps([name for name in blocked_modules if name in sys.modules]))\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    python_path = str(repo_root / "src")
    env = {
        **os.environ,
        "PYTHONPATH": f"{python_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
    }

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == []


def test_config_search_locations_print_numbers_paths_and_statuses(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each search location prints its number, its whole path, and whether it exists, on one line."""
    monkeypatch.chdir(narrow_markup_dir)
    existing = narrow_markup_dir / "config.yaml"
    existing.write_text("agents: {}\n", encoding="utf-8")
    missing = narrow_markup_dir / "missing.yaml"

    config_cli.print_config_search_locations({"MINDROOM_CONFIG_PATH": str(missing)}, title="Search locations:")

    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"  1. {missing.resolve()} (not found)"
    assert lines[2] == f"  2. {existing.resolve()} (exists)"


def test_config_init_prints_env_and_config_paths_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A path with a bracketed folder, longer than the terminal is wide, prints whole on each `config init` line."""
    # An owner exported in the shell would win over the one this test saves in `.env`.
    monkeypatch.delenv(OWNER_MATRIX_USER_ID_ENV, raising=False)
    target = narrow_markup_dir / "config.yaml"
    env_path = narrow_markup_dir / ".env"
    init = ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--no-input"]

    created = runner.invoke(app, init).output.splitlines()
    env_path.write_text(f"{OWNER_MATRIX_USER_ID_ENV}=@Alice:fire:\n", encoding="utf-8")
    kept = runner.invoke(app, init).output.splitlines()
    overwritten = runner.invoke(app, [*init, "--force"]).output.splitlines()

    assert f"Env file created: {env_path}" in created
    assert f"Config created: {target}" in created
    assert f"  Edit {env_path}  Set your API keys (Matrix homeserver is prefilled)" in created
    assert f"Config file already exists: {target}" in kept
    assert f"Config unchanged: {target}" in kept
    assert f"Env file updated: {env_path}" in kept
    assert f"Generated MINDROOM_API_KEY in {env_path}; restart MindRoom if it is already running to apply it." in kept
    assert (
        f"Warning: {OWNER_MATRIX_USER_ID_ENV} in {env_path} is not a valid Matrix user ID "
        "('@Alice:fire:'), so the owner placeholders in config.yaml were left for you to replace."
    ) in kept
    assert f"Env file overwritten: {env_path}" in overwritten


def test_config_inspect_commands_print_the_config_path_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """`config show`, `path`, `validate`, `resolve`, and `edit` print a markup-like, long config path whole."""
    target = narrow_markup_dir / "config.yaml"

    def lines(*args: str, env: dict[str, str] | None = None) -> list[str]:
        return runner.invoke(app, ["config", *args, "--path", str(target)], env=env).output.splitlines()

    assert f"No config file found at: {target}" in lines("show")
    assert f"Validating configuration: {target}" in (validate := lines("validate"))
    assert f"Error: Configuration file not found: {target}" in validate
    assert f"Error: Configuration file not found: {target}" in lines("resolve")
    target.write_text("agents: !include missing.yaml\n", encoding="utf-8")
    assert f"Config file: {target}" in lines("show")
    assert f"Resolved config path: {target} (exists)" in lines("path")
    assert f"Error: Invalid configuration in {target}" in (invalid := lines("validate"))
    assert f"  * config: !include: included file 'missing.yaml' does not exist (in {target}, line 1)" in invalid
    edit = lines("edit", env={"EDITOR": "[missing]-editor"})
    assert f"Opening {target} with [missing]-editor..." in edit
    assert "Editor '[missing]-editor' not found." in edit


def test_config_validate_prints_configured_names_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The validate summary, missing-key warning, and automation issue keep long names and emoji codes as written."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY_FILE", raising=False)
    agent = "an_agent_name_long_enough_to_push_each_summary_line_past_eighty_columns"
    team = "a_team_name_long_enough_to_push_each_summary_line_past_eighty_columns"
    model = "a:fire:model_name_long_enough_to_push_each_summary_line_past_eighty_columns"
    target = narrow_markup_dir / "config.yaml"
    config_text = (
        f'models:\n  "{model}":\n    provider: anthropic\n    id: claude-sonnet-5-6\n'
        f'agents:\n  {agent}:\n    display_name: Assistant\n    model: "{model}"\n'
        f"teams:\n  {team}:\n    display_name: Team\n    role: Helps\n    agents: [{agent}]\n"
        f'    model: "{model}"\n'
        f'router:\n  model: "{model}"\n'
    )
    target.write_text(config_text, encoding="utf-8")

    valid = runner.invoke(app, ["config", "validate", "--path", str(target)]).output.splitlines()
    target.write_text(
        config_text.replace(
            "    display_name: Assistant\n",
            "    display_name: Assistant\n    automations:\n      - {name: weekly_digest, cron: '0 9 * * 1'}\n",
        ),
        encoding="utf-8",
    )
    rejected = runner.invoke(app, ["config", "validate", "--path", str(target)]).output.splitlines()

    assert f"  Agents: 1 ({agent})" in valid
    assert f"  Teams:  1 ({team})" in valid
    assert f"  Models: 1 ({model})" in valid
    assert f"  * anthropic: Set ANTHROPIC_API_KEY (models: {model})" in valid
    assert f"  agents.{agent}.automations: 'weekly_digest' is not provided by any loaded plugin" in rejected


def test_first_run_setup_prints_the_env_and_config_paths_whole_on_one_line(
    narrow_markup_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The first-run welcome, skipped key, typed key, and provider setup lines keep a markup-like, long path whole."""
    runtime_paths = constants_module.resolve_primary_runtime_paths(
        config_path=narrow_markup_dir / "config.yaml",
        process_env={},
    )
    env_path = runtime_paths.env_path

    from mindroom.cli.setup_detection import KeyCheckResult  # noqa: PLC0415

    config_cli.create_first_run_config(runtime_paths, provider="openai", interactive=False)
    with (
        patch.object(config_cli, "select", return_value="mindroom.chat"),
        patch.object(config_cli, "secret", return_value="sk-typed"),
        patch("mindroom.cli.setup_detection.detect_single_provider", return_value=None),
        patch(
            "mindroom.cli.setup_detection.verify_provider_api_key",
            return_value=KeyCheckResult(status="valid"),
        ),
    ):
        config_cli.create_first_run_config(runtime_paths, provider="openai", interactive=True)
    config_cli.create_first_run_config(runtime_paths, provider="bedrock_claude", interactive=False)

    lines = capsys.readouterr().out.splitlines()
    assert (
        f"Welcome to MindRoom! Let's create your config at {runtime_paths.config_path} for MindRoom Chat (mindroom.chat)."
    ) in lines
    assert (
        "Skipped. Connect your provider in the dashboard once MindRoom is running, "
        f"or add OPENAI_API_KEY to {env_path} and restart `mindroom run`."
    ) in lines
    assert f"Env file updated: {env_path} (OPENAI_API_KEY)" in lines
    assert f"  Set your AWS Bedrock region and credentials in {env_path} and restart `mindroom run`" in lines


def test_dashboard_key_warnings_print_the_address_and_env_path_whole_on_one_line(
    narrow_markup_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The open-dashboard warning keeps an IPv6 address Rich would read as markup, and the key lines a long path."""
    runtime_paths = constants_module.resolve_runtime_paths(
        config_path=narrow_markup_dir / "config.yaml",
        process_env={"MINDROOM_WORKER_BACKEND": "docker"},
    )
    env_path = runtime_paths.env_path

    config_cli.warn_dashboard_without_key("[fe80::1]:8765", env_path, ", or pass --api-host 127.0.0.1.")
    with patch.object(config_cli, "write_private_env_text", side_effect=OSError("read-only [mount]")):
        config_cli.ensure_dashboard_api_key(runtime_paths, dashboard_has_credential=False, non_loopback=False)
    config_cli.ensure_dashboard_api_key(runtime_paths, dashboard_has_credential=False, non_loopback=False)

    lines = capsys.readouterr().out.splitlines()
    assert (
        "Warning: The dashboard API listens on [fe80::1]:8765 without MINDROOM_API_KEY, "
        "so anyone who can reach that address can administer MindRoom."
    ) in lines
    assert f"  Set MINDROOM_API_KEY in {env_path}, or pass --api-host 127.0.0.1." in lines
    assert (
        "Warning: Dedicated workers can reach the dashboard API without MINDROOM_API_KEY, "
        f"and {env_path} could not be updated: read-only [mount]"
    ) in lines
    assert f"Generated MINDROOM_API_KEY in {env_path}; use this key to sign in to the dashboard." in lines


def test_run_prints_the_dashboard_key_remedy_with_the_env_path_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mindroom run` on an open dashboard names the `.env` to set the key in, whole, even under a bracketed folder."""
    for name in ("MINDROOM_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY", "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    cfg = narrow_markup_dir / "config.yaml"
    _write_minimal_runtime_config(cfg)
    (narrow_markup_dir / ".env").write_text("MINDROOM_API_KEY=\n", encoding="utf-8")

    with patch("mindroom.orchestrator.main", AsyncMock()):
        result = _invoke_with_runtime(["run"], cfg)

    assert result.exit_code == 0, result.output
    env_path = (narrow_markup_dir / ".env").resolve()
    assert f"  Set MINDROOM_API_KEY in {env_path}, or pass --api-host 127.0.0.1." in result.output.splitlines()


def test_run_prints_errors_and_the_homeserver_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mindroom run` prints each error and the homeserver it names as written, whole on one line, without raising."""
    for name in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    cfg = narrow_markup_dir / "config.yaml"
    text = str(narrow_markup_dir)
    homeserver = f"https://matrix.example.test{text}"
    dashboard_url = f"http://admin.example.org{text}"

    def run(*args: str, error: Exception | None = None, env: dict[str, str] | None = None) -> list[str]:
        with (
            patch("mindroom.orchestrator.main", AsyncMock(side_effect=error)),
            patch("mindroom.cli.main.create_first_run_config", side_effect=OSError(f"Permission denied: '{cfg}'")),
            patch("mindroom.cli.connect.pair_local_install", side_effect=ValueError(f"Approval for {text} failed")),
        ):
            return _invoke_with_runtime(["run", "--no-api", *args], cfg, env=env).output.splitlines()

    first_run = run("--provider", "openai")
    _write_minimal_runtime_config(cfg)
    pairing = run(env={"MINDROOM_PROVISIONING_URL": "https://mindroom.chat"})
    refused = run(env={"MINDROOM_DASHBOARD_URL": dashboard_url})
    failed = run(error=PermanentStartupError(f"Cannot read {text}"))
    unreachable = run(
        error=ConnectionRefusedError(f"Connection to {homeserver} refused"),
        env={"MATRIX_HOMESERVER": homeserver},
    )

    assert f"Error: Permission denied: '{cfg}'" in first_run
    assert f"Error: Approval for {text} failed" in pairing
    assert any(line.startswith("Error: ") and f"'{dashboard_url}'" in line for line in refused)
    assert f"Error: Cannot read {text}" in failed
    assert f"  Details: Connection to {homeserver} refused" in unreachable
    assert f"  2. MATRIX_HOMESERVER is set correctly (current: {homeserver})" in unreachable


def test_run_prints_a_long_dashboard_address_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """The Dashboard and API URLs for a host name longer than the terminal is wide print whole on one line."""
    cfg = narrow_markup_dir / "config.yaml"
    _write_minimal_runtime_config(cfg)
    host = f"mindroom.{'a-long-subdomain-label-' * 3}example.org"

    with (
        patch("mindroom.orchestrator.main", AsyncMock()),
        patch("mindroom.frontend_assets.ensure_frontend_dist_dir", return_value=narrow_markup_dir),
    ):
        result = _invoke_with_runtime(["run", "--api-host", host], cfg)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"Dashboard: http://{host}:8765" in lines
    assert f"API: http://{host}:8765/api" in lines


def test_avatar_commands_print_their_errors_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """`avatars generate` and `avatars sync` print a failure that names a markup-like, long path as written."""
    cfg = narrow_markup_dir / "config.yaml"
    _write_minimal_runtime_config(cfg)
    text = str(narrow_markup_dir)

    with patch(
        "mindroom.avatar_generation.run_avatar_generation",
        AsyncMock(side_effect=AvatarGenerationError(f"Cannot write {text}")),
    ):
        generated = _invoke_with_runtime(["avatars", "generate"], cfg).output.splitlines()
    with patch(
        "mindroom.avatar_generation.set_room_avatars_in_matrix",
        AsyncMock(side_effect=AvatarSyncError(f"Cannot read {text}")),
    ):
        synced = _invoke_with_runtime(["avatars", "sync"], cfg).output.splitlines()

    assert f"Error: Cannot write {text}" in generated
    assert f"Error: Cannot read {text}" in synced


def test_journal_adopt_prints_the_journals_and_a_refusal_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """`journal adopt` prints the bound journal, the configured one, and a refusal as written, each on one line."""
    cfg = narrow_markup_dir / "config.yaml"
    _write_minimal_runtime_config(cfg)
    text = str(narrow_markup_dir)
    previous = f"postgres {text}/old"
    description = f"postgres {text}/new"
    opening = "mindroom.event_journal.opening"

    with (
        patch(f"{opening}.describe_event_journal", return_value=description),
        patch(f"{opening}.current_binding_description", return_value=previous),
        patch(f"{opening}.adopt_event_journal", AsyncMock(return_value=2)),
    ):
        bound = _invoke_with_runtime(["journal", "adopt"], cfg, input="y\n").output.splitlines()
    with (
        patch(f"{opening}.describe_event_journal", return_value=description),
        patch(f"{opening}.current_binding_description", return_value=None),
        patch(f"{opening}.adopt_event_journal", AsyncMock(side_effect=EventJournalBindingError(f"{text} is in use"))),
    ):
        refused = _invoke_with_runtime(["journal", "adopt"], cfg).output.splitlines()

    assert f"This install is bound to {previous}." in bound
    assert (
        f"Adopting {description} gives up the deduplication, delivery, and recovery history held in the bound journal."
    ) in bound
    assert f"Bound this install to {description} (generation 2)." in bound
    assert f"Not adopted: {text} is in use" in refused


def test_threads_export_prints_the_output_folder_and_errors_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """`threads export` prints its output folder, each failure, and an export error as written, each on one line."""
    cfg = narrow_markup_dir / "config.yaml"
    text = str(narrow_markup_dir)
    output_dir = narrow_markup_dir / "exports"
    room = ThreadExportRoom(key="lobby", room_id="!lobby:localhost", alias="#lobby:localhost", name="Lobby")
    stats = ThreadExportStats(
        output_dir=output_dir,
        threads_unchanged=1,
        failed_items=(
            failure_for_target(f"cannot write {text}"),
            failure_for_room(room, f"cannot read {text}", thread_id="$thread:localhost"),
        ),
    )
    export = "mindroom.cli.thread_export.request_thread_export"

    with patch(export, new=AsyncMock(return_value=stats)):
        exported = _invoke_with_runtime(["threads", "export"], cfg).output.splitlines()
    with patch(export, new=AsyncMock(side_effect=ValueError(f"Refused {text}"))):
        refused = _invoke_with_runtime(["threads", "export"], cfg).output.splitlines()
    with patch(export, new=AsyncMock(side_effect=OSError(f"Cannot reach {text}"))):
        unreachable = _invoke_with_runtime(["threads", "export"], cfg).output.splitlines()

    assert f"Exported 0/0 threads from 0 room(s) to {output_dir} (1 unchanged)" in exported
    assert f"Failed target: cannot write {text}" in exported
    assert f"Failed: lobby $thread:localhost: cannot read {text}" in exported
    assert f"Error: Refused {text}" in refused
    assert f"Error: Cannot reach {text}" in unreachable


def test_connect_prints_its_errors_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """`mindroom connect` prints a self-hosted refusal and a pairing error as written, each on one line."""
    cfg = narrow_markup_dir / "config.yaml"
    text = str(narrow_markup_dir)
    connect = ["connect", "--path", str(cfg)]

    with patch("mindroom.cli.connect.self_hosted_pairing_error", return_value=f"{text} is self-hosted"):
        refused = runner.invoke(app, connect).output.splitlines()
    with patch("mindroom.cli.connect.pair_local_install", side_effect=ValueError(f"Cannot save {text}")):
        failed = runner.invoke(app, [*connect, "--provisioning-url", "https://mindroom.chat"]).output.splitlines()

    assert f"Error: {text} is self-hosted" in refused
    assert f"Error: Cannot save {text}" in failed


def test_config_init_prints_the_llama_cpp_commands_whole_on_one_line(narrow_markup_dir: Path) -> None:
    """The llama.cpp server commands, longer than the terminal is wide, print unwrapped so they copy whole."""
    target = narrow_markup_dir / "config.yaml"

    result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "llama_cpp", "--no-input"])

    lines = result.output.splitlines()
    assert f"  {llama_cpp_server_command(LLAMA_CPP_GEMMA)}  Start the default local model server" in lines
    assert f"  {llama_cpp_server_command(LLAMA_CPP_QWEN)}  Start the larger local model option" in lines


def test_load_config_quiet_restores_unconfigured_structlog(tmp_path: Path) -> None:
    """Quiet CLI loads must exercise and restore the default structlog path."""
    config_path = tmp_path / "config.yaml"
    _write_minimal_runtime_config(config_path)
    runtime_paths = constants_module.resolve_primary_runtime_paths(config_path=config_path, process_env={})

    configure_default_logging()
    with patch.object(structlog, "configure", wraps=structlog.configure) as configure:
        loaded_config = config_cli.load_config_quiet(runtime_paths)

    assert isinstance(configure.call_args_list[0].kwargs["logger_factory"], structlog.stdlib.LoggerFactory)
    assert loaded_config.agents
    assert uses_default_logging()
    assert isinstance(structlog.get_config()["logger_factory"], structlog.PrintLoggerFactory)


def test_activate_cli_runtime_explicit_path_keeps_exported_storage_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit CLI config paths should still honor exported MINDROOM_STORAGE_PATH."""
    config_path = tmp_path / "config.yaml"
    storage_path = tmp_path / "custom-storage"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_path))

    runtime_paths = activate_cli_runtime(config_path)

    assert runtime_paths.storage_root == storage_path.resolve()


def test_ensure_config_agent_docs_force_replaces_agents_symlink_without_clobbering_target(
    tmp_path: Path,
) -> None:
    """Force must replace a symlinked AGENTS.md instead of writing through it."""
    external_target = tmp_path / "external.md"
    external_target.write_text("external notes\n", encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    agents_doc = config_dir / "AGENTS.md"
    agents_doc.symlink_to(external_target)

    ensure_config_agent_docs(
        config_dir,
        config_path=config_dir / "config.yaml",
        storage_root=config_dir / "mindroom_data",
        force=True,
    )

    assert external_target.read_text(encoding="utf-8") == "external notes\n"
    assert not agents_doc.is_symlink()
    assert "# MindRoom Configuration" in agents_doc.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# mindroom config init
# ---------------------------------------------------------------------------


class TestConfigInit:
    """Tests for `mindroom config init`."""

    def test_init_creates_config(self, tmp_path: Path) -> None:
        """Config init creates a valid config.yaml at the target path."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target)], input="openai\n")
        assert result.exit_code == 0
        assert target.exists()
        content = target.read_text()
        assert "agents:" in content
        assert "models:" in content
        assert "access_model" not in content
        assert "authorization:" in content
        assert "matrix_space:\n  enabled: true\n  name: MindRoom" in content
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER in content
        config = yaml.safe_load(content)
        assert config["matrix_space"]["include_personal_rooms"] is True
        assert "personal_rooms" not in config
        assert config["administrators"] == [OWNER_MATRIX_USER_ID_PLACEHOLDER]
        assert config["room_defaults"]["invite_users"] == [OWNER_MATRIX_USER_ID_PLACEHOLDER]
        assert config["room_defaults"]["admins"] == [OWNER_MATRIX_USER_ID_PLACEHOLDER]

    @pytest.mark.parametrize(
        ("provider", "matrix_server", "hint"),
        [
            (
                "claude_code",
                "mindroom.chat",
                "Run `claude auth login` before starting MindRoom (Matrix homeserver is prefilled)",
            ),
            (
                "claude_code",
                "self-hosted",
                "Set your Matrix homeserver and run `claude auth login` before starting MindRoom",
            ),
            ("openai", "mindroom.chat", "Set your API keys (Matrix homeserver is prefilled)"),
            ("openai", "self-hosted", "Set your API keys and Matrix homeserver"),
        ],
    )
    def test_init_next_steps_name_the_setup_for_the_preset_and_matrix_server(
        self,
        tmp_path: Path,
        provider: str,
        matrix_server: str,
        hint: str,
    ) -> None:
        """The `.env` next step says what the chosen preset needs, worded for the Matrix server choice."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--provider", provider, "--matrix-server", matrix_server],
            terminal_width=200,
        )

        assert result.exit_code == 0, result.output
        assert f"Edit {tmp_path.resolve() / '.env'} {hint}" in normalize_console_output(result.output)

    def test_init_defaults_to_openai_for_mindroom_chat(self, tmp_path: Path) -> None:
        """mindroom.chat should default to OpenAI without prompting for a provider."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target)], input="\n")
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "openai"
        assert config["models"]["default"]["id"] == CONFIG_INIT_MODEL_PRESETS["openai"].id

    def test_init_adds_only_mindroom_style_mind(self, tmp_path: Path) -> None:
        """Starter config should include only the Mind agent in its personal room."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert list(config["agents"]) == ["mind"]
        mind = config["agents"]["mind"]

        assert mind["display_name"] == "Mind"
        assert mind["include_default_tools"] is False
        assert "learning" not in mind
        assert mind["memory_backend"] == "file"
        assert mind["rooms"] == ["personal"]
        assert config["rooms"]["personal"]["description"]  # becomes the topic, so no model call writes one
        assert mind["access"] == {
            "current_room_members": False,
            "members_of_rooms": ["personal"],
            "users": [],
        }
        assert mind["context_files"] == [
            "SOUL.md",
            "AGENTS.md",
            "USER.md",
            "IDENTITY.md",
            "TOOLS.md",
            "HEARTBEAT.md",
        ]
        assert "knowledge_bases" not in mind
        assert mind["tools"] == [
            "shell",
            "coding",
            "memory",
            "scheduler",
            "update_awareness",
            "matrix_message",
            {"name": "todo", "defer": True},
            {"name": "temporary_secrets", "defer": True},
            {"name": "egress_credentials", "defer": True},
            {"name": "config_manager", "defer": True},
            {"name": "duckduckgo", "defer": True},
            {"name": "website", "defer": True},
            {"name": "browser", "defer": True},
            {"name": "matrix_room", "defer": True},
            {"name": "thread_model", "defer": True},
            {"name": "thread_tags", "defer": True},
            {"name": "thread_links", "defer": True},
            {"name": "thread_summary", "defer": True},
            {"name": "thread_resolution", "defer": True},
            {"name": "thread_snooze", "defer": True},
            {"name": "personal_status", "defer": True},
            {"name": "compact_context", "defer": True},
            {"name": "triggers", "defer": True},
            {"name": "callback_manager", "defer": True},
            {"name": "chat_ui", "defer": True, "overrides": {"enable_show_canvas": True}},
            {"name": "usage_stats", "defer": True},
            {"name": "script", "defer": True},
            {"name": "workflow", "defer": True},
            {"name": "report_publishing", "defer": True},
            {"name": "matrix_user", "defer": True},
        ]
        # Mind's shell runs in MindRoom's process until a worker is set up, so the starter allows it there.
        assert config["defaults"]["worker_tools"] == []
        assert config["defaults"]["allow_shell_without_worker"] is True
        assert mind["delegate_to"] == ["mind"]
        assert mind["skill_learning"] == {"enabled": True}
        assert mind["automations"] == ["prompt_curation", "dreaming"]
        assert "mcp_servers" not in config
        assert config["tool_approval"]["rules"] == [
            {"match": "thread_resolution", "arguments": {"action": "resolve"}, "action": "require_approval"},
            {"match": "manage_config", "action": "require_approval"},
            {"match": "manage_agent", "action": "require_approval"},
            {"match": "manage_team", "action": "require_approval"},
            {"match": "matrix_user_write", "action": "require_approval"},
            {"match": "publish_report", "action": "require_approval"},
        ]
        # Background tool jobs are on by default, so the starter leaves the setting out.
        assert "background_tool_jobs" not in config
        config_manager_entry = next(
            entry for entry in load_config_yaml(target).agents["mind"].tools if entry.name == "config_manager"
        )
        assert config_manager_entry.defer is True
        thread_model_entry = next(
            entry for entry in load_config_yaml(target).agents["mind"].tools if entry.name == "thread_model"
        )
        assert thread_model_entry.defer is True
        assert mind["skills"] == ["mindroom-docs"]
        assert (
            "When helping with MindRoom setup, follow AGENTS.md and check the live state — don't guess."
            in mind["instructions"]
        )
        assert (
            "Meet the user at their technical level. If they ask you to configure something, do it; skip YAML or shell "
            "details unless they ask." in mind["instructions"]
        )
        assert "knowledge_bases" not in config
        assert config["memory"]["backend"] == "file"
        assert config["memory"]["embedder"]["provider"] == "sentence_transformers"
        assert config["memory"]["embedder"]["config"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert "file" not in config["memory"]
        assert config["memory"]["search"] == {
            "mode": "semantic",
            "include": ["memory/**/*.md"],
            "include_entrypoint": False,
        }
        assert config["memory"]["auto_flush"]["enabled"] is True
        assert config["defaults"]["tools"] == ["scheduler", "update_awareness"]
        assert "openclaw_compat" not in target.read_text()

        env_content = (tmp_path / ".env").read_text()
        assert f"MINDROOM_STORAGE_PATH={(tmp_path / 'mindroom_data').resolve()}" in env_content

        validation = runner.invoke(
            app,
            ["config", "validate", "--path", str(target)],
            env={"OPENAI_API_KEY": "sk-test"},
        )
        assert validation.exit_code == 0, validation.output
        assert "Configuration is valid." in validation.output

    def test_init_creates_mind_workspace_files(self, tmp_path: Path) -> None:
        """Starter config should scaffold the required canonical workspace files."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0

        workspace = tmp_path / "mindroom_data" / "agents" / "mind" / "workspace"
        assert workspace.exists()
        assert (workspace / "memory").exists()
        assert (workspace / "SOUL.md").exists()
        assert (workspace / "AGENTS.md").exists()
        assert (workspace / "USER.md").exists()
        assert (workspace / "IDENTITY.md").exists()
        assert (workspace / "TOOLS.md").exists()
        assert (workspace / "HEARTBEAT.md").exists()
        assert (workspace / "MEMORY.md").exists()
        assert not (workspace / "BOOT.md").exists()
        tools_notes = (workspace / "TOOLS.md").read_text(encoding="utf-8")
        assert f"- Active config file: {json.dumps(str(target.resolve()))}" in tools_notes

    def test_mind_workspace_refuses_tools_notes_linked_after_scaffold(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Worker code that swaps TOOLS.md for a link after the scaffold checked it cannot redirect the config note."""
        outside = tmp_path / "outside.txt"
        outside.write_text("operator file\n", encoding="utf-8")
        scaffold = workspaces_module.ensure_workspace_template

        def scaffold_then_swap(workspace_path: Path, *, template: str, force: bool = False) -> None:
            scaffold(workspace_path, template=template, force=force)
            (workspace_path / "TOOLS.md").unlink()
            (workspace_path / "TOOLS.md").symlink_to(outside)

        monkeypatch.setattr(workspaces_module, "ensure_workspace_template", scaffold_then_swap)

        with pytest.raises(OSError, match="symbolic links"):
            config_cli._ensure_mind_workspace(tmp_path / "workspace", config_path=tmp_path / "config.yaml", force=False)
        assert outside.read_text(encoding="utf-8") == "operator file\n"

    def test_mind_workspace_config_note_keeps_tools_notes_permissions(self, tmp_path: Path) -> None:
        """Recording the config path rewrites TOOLS.md with the permissions its owner gave it."""
        workspace = tmp_path / "workspace"
        workspaces_module.ensure_workspace_template(workspace, template="mind")
        (workspace / "TOOLS.md").chmod(0o600)

        config_cli._ensure_mind_workspace(workspace, config_path=tmp_path / "config.yaml", force=False)

        assert "- Active config file:" in (workspace / "TOOLS.md").read_text(encoding="utf-8")
        assert stat.S_IMODE((workspace / "TOOLS.md").stat().st_mode) == 0o600

    def test_init_creates_agent_rescue_docs(self, tmp_path: Path) -> None:
        """Config init seeds AGENTS.md for repair agents."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0

        agents_doc = tmp_path / "AGENTS.md"
        assert agents_doc.is_file()
        assert not (tmp_path / "CLAUDE.md").exists()

        content = agents_doc.read_text(encoding="utf-8")
        assert "https://docs.mindroom.chat/" in content
        assert (
            "https://raw.githubusercontent.com/mindroom-ai/mindroom/refs/heads/main/"
            "skills/mindroom-docs/references/llms.txt" in content
        )
        assert (
            "https://raw.githubusercontent.com/mindroom-ai/mindroom/refs/heads/main/"
            "skills/mindroom-docs/references/llms-full.txt" in content
        )
        assert "mindroom config validate" in content
        assert "mindroom service status" in content
        assert "mindroom service restart" in content
        assert "`config.yaml`" in content
        assert str((tmp_path / "mindroom_data").resolve()) in content
        assert "Agent docs created" in normalize_console_output(result.output)

    def test_init_preserves_existing_agent_docs_without_force(self, tmp_path: Path) -> None:
        """Config init must not clobber a user-authored AGENTS.md."""
        target = tmp_path / "config.yaml"
        agents_doc = tmp_path / "AGENTS.md"
        agents_doc.write_text("custom agents notes\n", encoding="utf-8")

        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0
        assert agents_doc.read_text(encoding="utf-8") == "custom agents notes\n"

    def test_init_force_replaces_agent_docs(self, tmp_path: Path) -> None:
        """Config init --force regenerates the agent docs."""
        target = tmp_path / "config.yaml"
        agents_doc = tmp_path / "AGENTS.md"
        agents_doc.write_text("stale\n", encoding="utf-8")

        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai", "--force"])
        assert result.exit_code == 0
        assert "# MindRoom Configuration" in agents_doc.read_text(encoding="utf-8")

    def test_init_rerun_keeps_agent_docs(self, tmp_path: Path) -> None:
        """A second config init leaves the seeded docs in place."""
        target = tmp_path / "config.yaml"
        first = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert first.exit_code == 0

        second = runner.invoke(app, ["config", "init", "--path", str(target), "--no-input"])
        assert second.exit_code == 0
        assert (tmp_path / "AGENTS.md").is_file()
        assert "Agent docs created" not in normalize_console_output(second.output)

    def test_init_respects_storage_path_override(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Starter config should scaffold the Mind workspace under MINDROOM_STORAGE_PATH when set."""
        target = tmp_path / "config.yaml"
        storage_root = tmp_path / "custom-storage"
        monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))

        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        workspace = storage_root / "agents" / "mind" / "workspace"
        assert workspace.exists()
        assert (workspace / "memory").exists()
        assert (workspace / "SOUL.md").exists()
        assert (workspace / "MEMORY.md").exists()
        agents_template = (workspace / "AGENTS.md").read_text(encoding="utf-8")
        assert "## 🧭 MindRoom Setup" in agents_template
        assert "discover and use `config_manager`" in agents_template
        assert "active config path recorded in `TOOLS.md`" in agents_template
        assert "The active Matrix homeserver is listed in the runtime context" in agents_template
        assert "MindRoom Chat at `https://chat.mindroom.chat`" in agents_template
        assert "supports custom homeservers" in agents_template
        assert "The MindRoom dashboard is a separate app" in agents_template
        assert "If `config_manager` returns a target-agent `connect_url`" in agents_template
        assert "Newly configured tools may not be available to the current agent or current run" in agents_template
        assert "`*_connection_status` or `*_list_tools`" in agents_template
        assert "`reset_required: true`, relay the recovery instructions in its `error`" in agents_template
        assert "For other `oauth_connection_required: true` results" in agents_template
        assert "loopback URL (`localhost`, `127.0.0.1`, or `::1`)" in agents_template
        assert "`https://mindroom.chat`" not in agents_template
        assert "knowledge_bases" not in config

        env_content = (tmp_path / ".env").read_text()
        assert f"MINDROOM_STORAGE_PATH={storage_root.resolve()}" in env_content

    def test_init_runtime_storage_override_keeps_mind_workspace_in_sync(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The starter Mind workspace should follow the active runtime storage root, not the init-time one."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0

        runtime_storage = tmp_path / "alternate-storage"
        monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(runtime_storage))

        config = load_config_yaml(target)
        assert "mind_memory" not in config.knowledge_bases

        ensure_default_agent_workspaces(config, resolve_runtime_paths(config_path=target))
        runtime_workspace = runtime_storage / "agents" / "mind" / "workspace"
        assert (runtime_workspace / "SOUL.md").exists()
        assert (runtime_workspace / "AGENTS.md").exists()
        assert (runtime_workspace / "USER.md").exists()
        assert (runtime_workspace / "IDENTITY.md").exists()
        assert (runtime_workspace / "TOOLS.md").exists()
        assert (runtime_workspace / "HEARTBEAT.md").exists()
        assert (runtime_workspace / "MEMORY.md").exists()
        template_memory = (
            Path(__file__).resolve().parents[1] / "src" / "mindroom" / "cli" / "templates" / "mind_data" / "MEMORY.md"
        )
        assert (runtime_workspace / "MEMORY.md").read_text(encoding="utf-8") == template_memory.read_text(
            encoding="utf-8",
        )

    def test_init_without_path_uses_detected_default_location(
        self,
        tmp_path: Path,
    ) -> None:
        """Config init without --path should write to the detected config location."""
        default_cfg = tmp_path / ".mindroom" / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init"],
            env={"MINDROOM_CONFIG_PATH": str(default_cfg)},
            input="openai\n",
        )

        assert result.exit_code == 0
        assert default_cfg.exists()
        assert (default_cfg.parent / ".env").exists()

    def test_init_preserved_env_without_storage_path_uses_literal_storage_root(
        self,
        tmp_path: Path,
    ) -> None:
        """Preserving an env file without MINDROOM_STORAGE_PATH must not emit a broken placeholder path."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-existing\n", encoding="utf-8")

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--provider", "openai"],
            input="n\n",
        )

        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert "knowledge_bases" not in config
        assert "${MINDROOM_STORAGE_PATH}" not in target.read_text()
        assert (tmp_path / "mindroom_data" / "agents" / "mind" / "workspace").exists()
        env_content = env_path.read_text()
        assert env_content.startswith("ANTHROPIC_API_KEY=sk-existing\n")
        assert "MINDROOM_STORAGE_PATH" not in env_content

    def test_init_mindroom_chat_writes_hosted_matrix_defaults(self, tmp_path: Path) -> None:
        """mindroom.chat should prefill hosted Matrix defaults and explain that pairing replaces the token."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat"])
        assert result.exit_code == 0
        config_content = target.read_text()
        assert "mindroom_user:" not in config_content

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "MATRIX_SERVER_NAME=mindroom.chat" in env_content
        assert "MINDROOM_PROVISIONING_URL=https://mindroom.chat" in env_content
        assert "MATRIX_REGISTRATION_TOKEN=\n" in env_content
        assert "lets `mindroom run` pair with your MindRoom Chat account" in env_content
        assert "Leave MATRIX_REGISTRATION_TOKEN empty on mindroom.chat" in env_content
        assert "recommended for mindroom.chat" not in env_content
        assert "\n\n\n# AI provider API keys" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output

    def test_init_mindroom_chat_vertexai_claude_writes_hosted_vertex_defaults(self, tmp_path: Path) -> None:
        """Hosted Vertex config should use Vertex Claude defaults and hosted Matrix settings."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert "mindroom_user" not in config
        assert config["models"]["default"]["provider"] == "vertexai_claude"
        assert config["models"]["default"]["id"] == "claude-sonnet-5-6"

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "ANTHROPIC_VERTEX_PROJECT_ID=your-gcp-project-id" in env_content
        assert "CLOUD_ML_REGION=global" in env_content
        assert "gcloud auth application-default login" in env_content
        assert "\nOPENAI_API_KEY=" not in env_content
        assert "\nOPENROUTER_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output
        assert "Vertex AI project/region" in output
        assert "Google" in output
        assert "auth" in output

    def test_init_mindroom_chat_vertexai_claude_updates_existing_env_with_hosted_defaults(
        self,
        tmp_path: Path,
    ) -> None:
        """mindroom.chat should append Matrix defaults when preserving an existing `.env`."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text(
            "ANTHROPIC_VERTEX_PROJECT_ID=existing-project\nCLOUD_ML_REGION=europe-west4\n",
            encoding="utf-8",
        )

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
            input="n\n",
        )

        assert result.exit_code == 0
        env_content = env_path.read_text(encoding="utf-8")
        assert "ANTHROPIC_VERTEX_PROJECT_ID=existing-project" in env_content
        assert "CLOUD_ML_REGION=europe-west4" in env_content
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "MATRIX_SERVER_NAME=mindroom.chat" in env_content
        assert "MINDROOM_PROVISIONING_URL=https://mindroom.chat" in env_content
        assert "MINDROOM_NAMESPACE=" in env_content
        assert "MATRIX_REGISTRATION_TOKEN=" in env_content
        assert "Env file updated" in normalize_console_output(result.output)

    def test_init_mindroom_chat_updates_connect_created_env_with_hosted_defaults(
        self,
        tmp_path: Path,
    ) -> None:
        """Running `connect` before `config init` should not strand hosted Matrix defaults."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text(
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\n"
            "MINDROOM_LOCAL_CLIENT_ID=client-123\n"
            "MINDROOM_LOCAL_CLIENT_SECRET=secret-123\n"
            "MINDROOM_NAMESPACE=a1b2c3d4\n",
            encoding="utf-8",
        )

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
            input="n\n",
        )

        assert result.exit_code == 0
        env_content = env_path.read_text(encoding="utf-8")
        assert "MINDROOM_LOCAL_CLIENT_ID=client-123" in env_content
        assert "MINDROOM_LOCAL_CLIENT_SECRET=secret-123" in env_content
        assert env_content.count("MINDROOM_PROVISIONING_URL=") == 1
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "MATRIX_SERVER_NAME=mindroom.chat" in env_content
        assert "MATRIX_REGISTRATION_TOKEN=" in env_content

    def test_init_mindroom_chat_uses_connect_created_owner_env(
        self,
        tmp_path: Path,
    ) -> None:
        """Running `connect` before `config init` should still fill owner access settings."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text(
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\n"
            "MINDROOM_LOCAL_CLIENT_ID=client-123\n"
            "MINDROOM_LOCAL_CLIENT_SECRET=secret-123\n"
            "MINDROOM_NAMESPACE=a1b2c3d4\n"
            f"{OWNER_MATRIX_USER_ID_ENV}=@alice:mindroom.chat\n",
            encoding="utf-8",
        )

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
            input="n\n",
        )

        assert result.exit_code == 0
        config_content = target.read_text(encoding="utf-8")
        config = yaml.safe_load(config_content)
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER not in config_content
        assert config["administrators"] == ["@alice:mindroom.chat"]
        assert config["room_defaults"]["invite_users"] == ["@alice:mindroom.chat"]
        assert config["room_defaults"]["admins"] == ["@alice:mindroom.chat"]

    def test_init_mindroom_chat_warns_about_a_saved_owner_it_cannot_use(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A saved owner outside the current Matrix grammar is reported, under a blank export too, not dropped."""
        target = tmp_path / "config.yaml"
        (tmp_path / ".env").write_text(f"{OWNER_MATRIX_USER_ID_ENV}=@Alice:selfhosted.example\n", encoding="utf-8")
        monkeypatch.setenv(OWNER_MATRIX_USER_ID_ENV, "")

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
            input="n\n",
        )

        assert result.exit_code == 0
        expected = f"{OWNER_MATRIX_USER_ID_ENV} in {tmp_path / '.env'} is not a valid Matrix user ID ('@Alice:selfhosted.example')"
        assert expected in result.output
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER in target.read_text(encoding="utf-8")

    def test_init_names_the_environment_as_the_source_of_an_unusable_owner(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An owner that came from the process environment is not blamed on `.env`."""
        target = tmp_path / "config.yaml"
        monkeypatch.setenv(OWNER_MATRIX_USER_ID_ENV, "@Alice:selfhosted.example")

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "vertexai_claude",
            ],
            input="n\n",
        )

        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert f"{OWNER_MATRIX_USER_ID_ENV} in the environment is not a valid Matrix user ID" in output
        assert ".env is not a valid" not in output

    def test_init_mindroom_chat_codex_writes_hosted_codex_defaults(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hosted Codex config should use Codex defaults and hosted Matrix settings."""
        target = tmp_path / "config.yaml"
        monkeypatch.setattr(setup_detection, "_resolve_cli_path", lambda _: None)
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "absent-codex"))
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--provider", "codex"],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert "mindroom_user" not in config
        assert config["models"]["default"]["provider"] == "codex"
        assert config["models"]["default"]["id"] == CONFIG_INIT_MODEL_PRESETS["codex"].id
        assert config["models"]["default"]["context_window"] == CONFIG_INIT_MODEL_PRESETS["codex"].context_window
        assert config["models"]["default"]["extra_kwargs"]["reasoning_effort"] == "medium"
        assert "prompt_cache_key" not in config["models"]["default"]["extra_kwargs"]

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "Start MindRoom, then open Admin Dashboard → Credentials → Shared Model Connections" in env_content
        assert "Optional host fallback: run `codex login`" in env_content
        assert "# CODEX_HOME=~/.codex" in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content
        assert "\nOPENAI_API_KEY=" not in env_content
        assert "\nOPENROUTER_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output
        assert "Admin Dashboard → Credentials → Shared Model Connections and choose Connect Codex" in output
        assert "codex login" not in output

    @pytest.mark.parametrize("usable", [True, False])
    def test_init_codex_noninteractive_respects_saved_dashboard_login(self, tmp_path: Path, *, usable: bool) -> None:
        """Explicit Codex setup probes the saved login even without an interactive wizard."""
        target = tmp_path / "config.yaml"
        home = shared_codex_home(tmp_path / "mindroom_data")
        if usable:
            write_codex_auth(
                home,
                {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
            )
        else:
            home.mkdir(parents=True)
            (home / "auth.json").write_bytes(b"invalid saved login")

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--provider", "codex", "--no-input"],
            env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": None},  # The fixture writes a plaintext auth.json.
        )
        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        recovery = "Reconnect or disconnect shared Codex in the Admin Dashboard"
        assert (recovery in output) is not usable
        assert "Connect Codex" not in output
        assert "codex login" not in output

    @pytest.mark.parametrize("force", [True, False], ids=["replace-env", "keep-env"])
    def test_init_codex_checks_only_the_host_login_that_will_remain_configured(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        force: bool,
    ) -> None:
        """A login configured only in the old .env is not ready if setup replaces that file."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("CODEX_HOME", raising=False)
        monkeypatch.delenv("CODEX_HOME_FILE", raising=False)
        host = tmp_path / "host-codex"
        write_codex_auth(host, {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}})
        env_path = tmp_path / ".env"
        env_path.write_text(f"CODEX_HOME={host}\n", encoding="utf-8")

        args = ["config", "init", "--path", str(tmp_path / "config.yaml"), "--provider", "codex", "--no-input"]
        result = runner.invoke(app, [*args, "--force"] if force else args)
        assert result.exit_code == 0, result.output
        assert (f"CODEX_HOME={host}\n" in env_path.read_text(encoding="utf-8")) is not force
        assert ("Shared Model Connections and choose Connect Codex" in normalize_console_output(result.output)) is force

    def test_init_piped_self_hosted_codex_checks_saved_dashboard_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The piped provider picker uses the same readiness probe as --provider codex."""
        monkeypatch.setattr(config_cli, "terminal_is_interactive", lambda: False)
        monkeypatch.setattr(config_cli, "select", lambda *_: "codex")
        home = shared_codex_home(tmp_path / "mindroom_data")
        home.mkdir(parents=True)
        (home / "auth.json").write_bytes(b"unreadable login")
        args = ["config", "init", "--path", str(tmp_path / "config.yaml"), "--matrix-server", "self-hosted"]
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Reconnect or disconnect shared Codex in the Admin Dashboard" in output
        assert "choose Connect Codex" not in output

    def test_init_github_copilot_and_print_alias(self, tmp_path: Path) -> None:
        """Copilot starts with the portable `auto` model and documents its login and token options."""
        target = tmp_path / "config.yaml"
        args = ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--provider"]
        preview = runner.invoke(app, [*args, "copilot", "--print"])
        assert preview.exit_code == 0, preview.output
        assert not target.exists()
        assert not (tmp_path / ".env").exists()

        result = runner.invoke(app, [*args, "github_copilot", "--no-input"])
        assert result.exit_code == 0, result.output
        config = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert yaml.safe_load(preview.output) == config
        assert config["models"]["default"] == {
            "provider": "github_copilot",
            "id": "auto",
            "display_name": "GitHub Copilot Auto",
        }
        validate_config_with_runtime(config, resolve_runtime_paths(config_path=target, process_env={}))
        env_content = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "Run `copilot login` as the user that runs MindRoom" in env_content
        assert "# COPILOT_GITHUB_TOKEN=\n" in env_content
        assert "mindroom[github_copilot]" in env_content
        output = normalize_console_output(result.output)
        assert "Run `copilot login` or set `COPILOT_GITHUB_TOKEN` before starting MindRoom" in output

    def test_init_mindroom_chat_kimi_writes_hosted_kimi_defaults(self, tmp_path: Path) -> None:
        """Hosted Kimi config should use Kimi defaults and hosted Matrix settings."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--provider", "kimi"],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert "mindroom_user" not in config
        assert config["models"]["default"]["provider"] == "kimi"
        assert config["models"]["default"]["id"] == CONFIG_INIT_MODEL_PRESETS["kimi"].id
        assert config["models"]["default"]["context_window"] == CONFIG_INIT_MODEL_PRESETS["kimi"].context_window

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "Run `kimi` and `/login` before starting MindRoom." in env_content
        assert "# KIMI_CODE_HOME=~/.kimi-code" in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content
        assert "\nOPENAI_API_KEY=" not in env_content
        assert "\nOPENROUTER_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output
        assert "/login" in output

    def test_init_mindroom_chat_ollama_writes_hosted_ollama_defaults(
        self,
        tmp_path: Path,
    ) -> None:
        """Hosted Ollama config should use local Ollama models and hosted Matrix settings."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--provider", "ollama"],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert "mindroom_user" not in config
        # Ollama runs each model at the context size the request asks for, so history fits what Ollama loads, and the
        # models set no host, so the `.env` OLLAMA_HOST names their server as it does memory's.
        assert config["models"] == {
            "default": {
                "provider": "ollama",
                "id": OLLAMA_GEMMA,
                "context_window": 32_768,
                "extra_kwargs": {"options": {"num_ctx": 32_768}},
            },
            _LOCAL_QWEN_PRESET_NAME: {
                "provider": "ollama",
                "id": OLLAMA_QWEN,
                "context_window": 32_768,
                "extra_kwargs": {"options": {"num_ctx": 32_768}},
            },
        }
        assert load_config_yaml(target).models["default"].extra_kwargs == {"options": {"num_ctx": 32_768}}

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "OLLAMA_HOST=http://localhost:11434" in env_content
        assert f"ollama pull {OLLAMA_GEMMA}" in env_content
        assert f"ollama pull {OLLAMA_QWEN}" in env_content
        assert "\nOPENAI_API_KEY=" not in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output
        assert f"ollama pull {OLLAMA_GEMMA}" in output
        assert f"ollama pull {OLLAMA_QWEN}" in output
        assert "Ollama" in output

    def test_init_ollama_models_reach_the_server_the_env_file_names(self, tmp_path: Path) -> None:
        """Pointing the generated `.env` OLLAMA_HOST at another server moves every generated Ollama model to it."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "ollama"])
        assert result.exit_code == 0
        env_path = tmp_path / ".env"
        env_text = env_path.read_text()
        assert "OLLAMA_HOST=http://localhost:11434\n" in env_text
        env_path.write_text(
            env_text.replace("OLLAMA_HOST=http://localhost:11434\n", "OLLAMA_HOST=http://gpu.example:11434\n"),
        )
        runtime_paths = constants_module.resolve_primary_runtime_paths(config_path=target, process_env={})

        config = config_cli.load_config_quiet(runtime_paths)

        endpoints = {
            name: build_ollama_provider(model, runtime_paths).identity.endpoint for name, model in config.models.items()
        }
        assert endpoints == {"default": "http://gpu.example:11434", _LOCAL_QWEN_PRESET_NAME: "http://gpu.example:11434"}

    @pytest.mark.parametrize("provider_name", ["llama.cpp", "llama-cpp", "llama_cpp"])
    def test_init_mindroom_chat_llama_cpp_writes_hosted_openai_compatible_defaults(
        self,
        tmp_path: Path,
        provider_name: str,
    ) -> None:
        """llama.cpp provider should use local OpenAI-compatible server defaults and hosted Matrix."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "mindroom.chat", "--provider", provider_name],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert "mindroom_user" not in config
        assert config["models"]["default"]["provider"] == "llama_cpp"
        assert config["models"]["default"]["id"] == LLAMA_CPP_GEMMA
        assert config["models"]["default"]["context_window"] == 128_000
        assert config["models"]["default"]["extra_kwargs"] == {
            "api_key": "sk-no-key-required",
            "base_url": "http://localhost:8080/v1",
        }
        assert config["models"][_LOCAL_QWEN_PRESET_NAME]["provider"] == "llama_cpp"
        assert config["models"][_LOCAL_QWEN_PRESET_NAME]["id"] == LLAMA_CPP_QWEN
        assert config["models"][_LOCAL_QWEN_PRESET_NAME]["context_window"] == _LOCAL_QWEN_CONTEXT_WINDOW
        assert config["models"][_LOCAL_QWEN_PRESET_NAME]["extra_kwargs"] == {
            "api_key": "sk-no-key-required",
            "base_url": "http://localhost:8080/v1",
        }

        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert "OPENAI_BASE_URL=http://localhost:8080/v1" in env_content
        assert "OPENAI_API_KEY=sk-no-key-required" in env_content
        assert llama_cpp_server_command(LLAMA_CPP_GEMMA) in env_content
        assert llama_cpp_server_command(LLAMA_CPP_QWEN) in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "mindroom run" in output
        assert "mindroom connect --pair-code" not in output
        assert "link to approve" in output
        assert llama_cpp_server_command(LLAMA_CPP_GEMMA) in output
        assert llama_cpp_server_command(LLAMA_CPP_QWEN) in output
        assert "llama.cpp" in output

    def test_provider_menu_lists_every_preset_once(self) -> None:
        """Every preset `--provider` accepts can also be picked from the setup menu."""
        assert set(PROVIDER_PRESETS) == set(get_args(ProviderPreset))

    def test_init_help_separates_matrix_server_from_provider_presets(self) -> None:
        """Config init help should present Matrix server and model provider as separate choices."""
        result = runner.invoke(app, ["config", "init", "--help"])
        assert result.exit_code == 0

        output = normalize_console_output(result.output)
        assert "azure" in output
        assert "--matrix-server" in output
        assert "self-hosted" in output
        assert "mindroom.chat" in output
        assert "Default model provider" in output
        assert "llama.cpp" in output
        assert "llama_cpp" not in output
        assert "openai_sol" not in output
        assert "openai_luna" not in output
        assert "Use with --matrix-server" not in output
        assert "--profile" not in output
        assert "--minimal" not in output
        assert "--template" not in output
        assert "--print" in output

    def test_init_print_outputs_config_without_writing_files(self, tmp_path: Path) -> None:
        """Config init --print should preview YAML without creating config side effects."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "ollama",
                "--print",
            ],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(result.output)
        assert config["models"]["default"]["provider"] == "ollama"
        assert config["models"]["default"]["id"] == OLLAMA_GEMMA
        assert config["models"][_LOCAL_QWEN_PRESET_NAME]["id"] == OLLAMA_QWEN
        assert not target.exists()
        assert not (tmp_path / ".env").exists()
        assert not (tmp_path / "mindroom_data").exists()

        output = normalize_console_output(result.output)
        assert "Config created" not in output
        assert "Next steps" not in output

    def test_init_print_defaults_to_openai_without_prompting(self, tmp_path: Path) -> None:
        """Config init --print should produce only YAML when no provider is specified."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--print"])
        assert result.exit_code == 0

        config = yaml.safe_load(result.output)
        assert config["models"]["default"]["provider"] == "openai"
        assert "Which model provider should your agents use?" not in normalize_console_output(result.output)
        assert not target.exists()

    def test_init_print_ignores_existing_config_without_prompting(self, tmp_path: Path) -> None:
        """Config init --print should not prompt for or overwrite an existing config."""
        target = tmp_path / "config.yaml"
        target.write_text("existing: true\n", encoding="utf-8")

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "codex",
                "--print",
            ],
        )
        assert result.exit_code == 0

        config = yaml.safe_load(result.output)
        assert config["models"]["default"]["provider"] == "codex"
        assert target.read_text(encoding="utf-8") == "existing: true\n"
        assert "Overwrite existing config file?" not in normalize_console_output(result.output)

    def test_init_print_preserves_existing_env_and_storage_without_prompting(self, tmp_path: Path) -> None:
        """Config init --print should not touch existing .env or storage artifacts."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        storage_path = tmp_path / "mindroom_data"
        storage_marker = storage_path / "marker.txt"
        env_path.write_text("EXISTING=value\n", encoding="utf-8")
        storage_path.mkdir()
        storage_marker.write_text("keep me\n", encoding="utf-8")

        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "mindroom.chat",
                "--provider",
                "ollama",
                "--print",
            ],
            input="n\n",
        )
        assert result.exit_code == 0

        config = yaml.safe_load(result.output)
        assert config["models"]["default"]["provider"] == "ollama"
        assert not target.exists()
        assert env_path.read_text(encoding="utf-8") == "EXISTING=value\n"
        assert storage_marker.read_text(encoding="utf-8") == "keep me\n"

        output = normalize_console_output(result.output)
        assert "Overwrite existing .env file?" not in output
        assert "Config created" not in output
        assert "Next steps" not in output

    def test_init_self_hosted_omits_pairing_step(self, tmp_path: Path) -> None:
        """Self-hosted Matrix next steps should NOT mention pairing."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--provider", "openai"],
        )
        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "mindroom connect" not in output

    def test_init_creates_env_with_dashboard_key(self, tmp_path: Path) -> None:
        """Config init writes a random MINDROOM_API_KEY to .env."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target)], input="openai\n")
        assert result.exit_code == 0

        env_path = tmp_path / ".env"
        assert env_path.exists()

        content = env_path.read_text()
        backend_match = re.search(r"^MINDROOM_API_KEY=(.+)$", content, flags=re.MULTILINE)
        assert backend_match is not None
        assert backend_match.group(1)
        # VITE_API_KEY should NOT be in the template (the dashboard signs in through its login page)
        assert "VITE_API_KEY" not in content

    @pytest.mark.asyncio
    async def test_generated_matrix_user_approval(self, tmp_path: Path) -> None:
        """Validate the emitted config and check the runtime approval policy for every Matrix action."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0, result.output
        config = load_config_yaml(target)
        paths = constants_module.resolve_runtime_paths(config_path=target)
        assert any(tool.name == "matrix_user" and tool.defer for tool in config.agents["mind"].tools)
        for tool, actions, expected in (
            ("matrix_user_write", "send react edit redact join leave invite create_room mark_read", True),
            ("matrix_user_read", "rooms messages search room people download", False),
        ):
            for action in actions.split():
                required, _ = await evaluate_tool_approval(
                    config,
                    paths,
                    tool,
                    {"action": action},
                    "mind",
                    None,
                    toolkit_name="matrix_user",
                )
                assert required is expected, (tool, action)

    @pytest.mark.parametrize("existing", [None, "not-a-valid-key"])
    def test_init_does_not_rotate_credentials_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        existing: str | None,
    ) -> None:
        """First init generates a real key, and force keeps existing keys, even invalid literal keys."""
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        monkeypatch.delenv(name, raising=False)
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        args = ["config", "init", "--path", str(target), "--provider", "openai"]
        if existing is not None:
            env_path.write_text(f"export {name}={existing}\n", encoding="utf-8")
        else:
            generated = runner.invoke(app, args)
            assert generated.exit_code == 0, generated.output
            key = dotenv_values(env_path).get(name)
            assert key is not None
            assert len(decode_credentials_encryption_key(key)) == 32
            existing = key
        before = dotenv_values(env_path, interpolate=False)[name]
        result = runner.invoke(app, [*args, "--force"])
        assert result.exit_code == 0, result.output
        assert dotenv_values(env_path, interpolate=False)[name] == before
        assert "Matrix account sign-in needs" not in normalize_console_output(result.output)

    def test_init_force_switches_homeserver_with_a_referenced_credentials_key(self, tmp_path: Path) -> None:
        """Replacing .env writes the resolved key rather than silently keeping the old homeserver."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        key = "aW52ZW50ZWQta2V5LWZvci1hLXRlc3QtMzItYnl0ZXM="
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        env_path.write_text(
            f"MATRIX_HOMESERVER=https://custom.example.test\nOLD_KEY={key}\n{name}=${{OLD_KEY}}\n",
            encoding="utf-8",
        )
        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--provider",
                "openai",
                "--force",
                "--matrix-server",
                "mindroom.chat",
                "--no-input",
            ],
            env={name: None, "OLD_KEY": "not-the-file-value"},
        )
        assert result.exit_code == 0, result.output
        values = dotenv_values(env_path, interpolate=False)
        assert values["MATRIX_HOMESERVER"] == "https://mindroom.chat"
        assert values[name] == key
        assert "OLD_KEY" not in values
        assert key not in normalize_console_output(result.output)

    @pytest.mark.parametrize("reference", ["${MISSING_KEY}", "${KEY_ALIAS}"])
    def test_init_force_refuses_an_unresolved_credentials_key(
        self,
        tmp_path: Path,
        reference: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Refuse even a partial expansion before the Codex setup can write credentials."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        original_config = b"agents: {}\n"
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        original_env = (
            "MATRIX_HOMESERVER=https://custom.example.test\n"
            "KEY_ALIAS=invented-partial-value${MISSING_KEY}\n"
            f"{name}={reference}\n"
        )
        env_path.write_text(original_env, encoding="utf-8")
        target.write_bytes(original_config)

        def write_credentials(*_args: object, **_kwargs: object) -> tuple[object, None]:
            (tmp_path / "codex-credentials").write_text("fake login", encoding="utf-8")
            return default_model_selection("codex"), None

        sign_in = Mock(side_effect=write_credentials)
        monkeypatch.setattr(config_cli, "resolve_interactive_setup", sign_in)
        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--provider",
                "codex",
                "--force",
                "--matrix-server",
                "mindroom.chat",
                "--no-input",
            ],
            env={name: None, "MISSING_KEY": None},
        )
        assert result.exit_code == 1
        assert "Could not resolve" in normalize_console_output(result.output)
        assert "invented-partial-value" not in result.output
        assert env_path.read_text(encoding="utf-8") == original_env
        assert target.read_bytes() == original_config
        sign_in.assert_not_called()
        assert set(tmp_path.iterdir()) == {target, env_path}

    @pytest.mark.parametrize("mode", ["create", "replace"])
    @pytest.mark.parametrize("existing_state", [False, True])
    @pytest.mark.parametrize("blank", [False, True], ids=["missing", "blank"])
    def test_init_credential_key_only_for_fresh_storage(
        self,
        tmp_path: Path,
        mode: str,
        existing_state: bool,
        blank: bool,
    ) -> None:
        """Even non-credential state can depend on the store remaining unencrypted."""
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        storage = tmp_path / "storage"
        storage.mkdir()
        if existing_state:
            ca_key = storage / "egress_broker" / "ca.key"
            ca_key.parent.mkdir()
            ca_key.write_text("fake-unencrypted-ca-key", encoding="utf-8")
        target = tmp_path / "config.yaml"
        env_file = tmp_path / ".env"
        if mode != "create":
            env_file.write_text("OPENAI_API_KEY=sk-test\n" + (f"{name}=\n" if blank else ""), encoding="utf-8")
        args = ["config", "init", "--path", str(target), "--provider", "openai", "--no-input"]
        if mode == "replace":
            args.append("--force")
        result = runner.invoke(app, args, env={"MINDROOM_STORAGE_PATH": str(storage), name: None})
        assert result.exit_code == 0, result.output
        key = dotenv_values(env_file).get(name)
        assert bool(key) is not existing_state
        if key:
            assert len(decode_credentials_encryption_key(key)) == 32
        output = normalize_console_output(result.output)
        assert ("Matrix account sign-in needs" in output) is existing_state
        assert ("Key for stored credentials" in env_file.read_text(encoding="utf-8")) is not existing_state
        if existing_state:
            assert ca_key.read_text() == "fake-unencrypted-ca-key"

    @pytest.mark.parametrize("linked", [False, True], ids=["read-only", "symlink"])
    def test_init_keeps_protected_env_without_an_encryption_key(self, tmp_path: Path, linked: bool) -> None:
        """Init can write config without updating an operator-managed .env."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        original = "MINDROOM_API_KEY=existing-dashboard-key\n"
        if linked:
            source = tmp_path / "managed.env"
            source.write_text(original, encoding="utf-8")
            env_path.symlink_to(source)
        else:
            env_path.write_text(original, encoding="utf-8")
            env_path.chmod(0o444)
        result = runner.invoke(
            app,
            [
                "config",
                "init",
                "--path",
                str(target),
                "--matrix-server",
                "self-hosted",
                "--provider",
                "openai",
                "--no-input",
            ],
            env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": None, "MINDROOM_API_KEY": None},
        )
        assert result.exit_code == 0, result.output
        assert target.is_file()
        assert env_path.read_text(encoding="utf-8") == original
        assert env_path.is_symlink() is linked
        assert "Matrix account sign-in needs" in normalize_console_output(result.output)

    @pytest.mark.parametrize("replace_env", [False, True], ids=["keep", "replace"])
    def test_init_with_storage_override_leaves_previous_plaintext_storage_readable(
        self,
        tmp_path: Path,
        replace_env: bool,
    ) -> None:
        """Without the override, only a replacement env should use the fresh storage and generated key."""
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        target = tmp_path / "config.yaml"
        old_root = tmp_path / "storage"
        new_root = tmp_path / "storage #2"  # Unquoted, dotenv would read this back as `storage`.
        old_paths = resolve_runtime_paths(config_path=target, storage_path=old_root, process_env={})
        get_runtime_shared_credentials_manager(old_paths).save_credentials("example", {"value": "fixture"})
        env_path = tmp_path / ".env"
        original = "MINDROOM_STORAGE_PATH=storage\nMINDROOM_API_KEY=existing-dashboard-key\n"
        env_path.write_text(original, encoding="utf-8")
        args = [
            "config",
            "init",
            "--path",
            str(target),
            "--matrix-server",
            "self-hosted",
            "--provider",
            "openai",
            "--no-input",
        ]
        result = runner.invoke(
            app,
            [*args, "--force"] if replace_env else args,
            env={
                "MINDROOM_STORAGE_PATH": str(new_root),
                name: None,
                "MINDROOM_API_KEY": None,
            },
        )
        assert result.exit_code == 0, result.output
        paths = resolve_runtime_paths(config_path=target, process_env={})
        assert paths.storage_root == (new_root if replace_env else old_root)
        if replace_env:
            assert paths.env_value(name) is not None
        else:
            assert paths.env_value(name) is None
            assert env_path.read_text(encoding="utf-8") == original
            manager = get_runtime_shared_credentials_manager(paths)
            assert manager.read_saved_credentials("example") == {"value": "fixture"}
            assert "Matrix account sign-in needs" in normalize_console_output(result.output)

    def test_init_force_detects_existing_encrypted_codex_login(self, tmp_path: Path) -> None:
        """Provider detection retains the credential key that survives replacement."""
        key = "aW52ZW50ZWQta2V5LWZvci1hLXRlc3QtMzItYnl0ZXM="
        name = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
        target = tmp_path / "config.yaml"
        target.with_name(".env").write_text(f"OLD_KEY={key}\n{name}=${{OLD_KEY}}\n", encoding="utf-8")
        paths = resolve_runtime_paths(config_path=target, process_env={})
        write_codex_auth(
            shared_codex_home(paths.storage_root),
            {
                "auth_mode": "chatgpt",
                "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})},
                "mindroom_shared_login": True,
            },
            credentials_manager=get_runtime_shared_credentials_manager(paths),
        )
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--force", "--provider", "codex", "--no-input"],
            env={name: None},
        )
        assert result.exit_code == 0, result.output
        assert "Reconnect or disconnect shared Codex" not in normalize_console_output(result.output)
        assert "Matrix account sign-in needs" not in normalize_console_output(result.output)
        assert dotenv_values(target.with_name(".env")).get(name) == key

    def test_init_force_overwrites_existing_env(self, tmp_path: Path) -> None:
        """Config init --force should overwrite an existing .env file."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-existing\n")
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--force", "--provider", "openai"],
        )
        assert result.exit_code == 0
        new_content = env_path.read_text()
        assert "ANTHROPIC_API_KEY=sk-existing" not in new_content
        assert "OPENAI_API_KEY=" in new_content

    def test_init_prompts_to_overwrite_env_separately(self, tmp_path: Path) -> None:
        """Config init should ask separately about overwriting .env when it exists."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-existing\nMINDROOM_API_KEY=dashboard-existing\n")
        # Answer 'n' to .env overwrite prompt
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--provider", "openai"],
            input="n\n",
        )
        assert result.exit_code == 0
        assert "Overwrite existing .env file" in normalize_console_output(result.output)
        assert env_path.read_text().startswith("ANTHROPIC_API_KEY=sk-existing\nMINDROOM_API_KEY=dashboard-existing\n")

    def test_init_keeps_existing_env_without_storage_root_and_resolves_to_default_root(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Keeping an existing `.env` without MINDROOM_STORAGE_PATH should still produce a working starter config."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-existing\n", encoding="utf-8")
        monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--provider", "openai"],
            input="n\n",
        )

        assert result.exit_code == 0
        workspace = tmp_path / "mindroom_data" / "agents" / "mind" / "workspace"
        assert (workspace / "SOUL.md").exists()
        config = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "knowledge_bases" not in config
        assert (workspace / "memory").exists()

    def test_init_keeps_existing_env_storage_root_for_workspace(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Keeping an existing `.env` with MINDROOM_STORAGE_PATH should keep starter files under that root."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        custom_root = tmp_path / "custom-root"
        env_path.write_text(
            f"MINDROOM_STORAGE_PATH={custom_root}\nOPENAI_API_KEY=sk-existing\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--provider", "openai"],
            input="n\n",
        )

        assert result.exit_code == 0
        workspace = custom_root / "agents" / "mind" / "workspace"
        assert (workspace / "SOUL.md").exists()
        config = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "knowledge_bases" not in config
        assert (workspace / "memory").exists()
        assert env_path.read_text(encoding="utf-8").startswith(f"MINDROOM_STORAGE_PATH={custom_root}\n")

    def test_init_overwrites_env_when_confirmed(self, tmp_path: Path) -> None:
        """Config init should overwrite .env when user confirms."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-existing\n")
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--provider", "openai"],
            input="y\n",
        )
        assert result.exit_code == 0
        new_content = env_path.read_text()
        assert "ANTHROPIC_API_KEY=sk-existing" not in new_content
        assert "Env file overwritten" in normalize_console_output(result.output)

    def test_init_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        """Config init prompts before overwriting and aborts on 'n'."""
        target = tmp_path / "config.yaml"
        target.write_text("existing")
        result = runner.invoke(app, ["config", "init", "--path", str(target)], input="n\n")
        assert result.exit_code == 0
        assert target.read_text() == "existing"

    def test_init_force_overwrites(self, tmp_path: Path) -> None:
        """Config init --force overwrites without prompting."""
        target = tmp_path / "config.yaml"
        target.write_text("existing")
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--force", "--provider", "openai"],
        )
        assert result.exit_code == 0
        content = target.read_text()
        assert content != "existing"
        assert "agents:" in content

    def test_init_no_input_keeps_existing_config_and_recreates_missing_env(self, tmp_path: Path) -> None:
        """Config init --no-input keeps an existing config but still creates a missing .env."""
        target = tmp_path / "config.yaml"
        target.write_text("existing")
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--no-input"])
        assert result.exit_code == 0
        assert target.read_text() == "existing"
        assert "Keeping existing config.yaml" in normalize_console_output(result.output)
        env_content = (tmp_path / ".env").read_text()
        assert "MATRIX_HOMESERVER" in env_content

    def test_init_no_input_rerun_leaves_config_and_env_untouched(self, tmp_path: Path) -> None:
        """Config init --no-input is idempotent once config.yaml and a hosted .env exist."""
        target = tmp_path / "config.yaml"
        first = runner.invoke(app, ["config", "init", "--path", str(target), "--no-input"])
        assert first.exit_code == 0
        config_before = target.read_text()
        env_before = (tmp_path / ".env").read_text()
        second = runner.invoke(app, ["config", "init", "--path", str(target), "--no-input"])
        assert second.exit_code == 0
        assert target.read_text() == config_before
        assert (tmp_path / ".env").read_text() == env_before

    def test_init_no_input_keeps_existing_env_and_appends_hosted_defaults(self, tmp_path: Path) -> None:
        """Config init --no-input preserves .env values and only appends missing hosted defaults."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("ANTHROPIC_API_KEY=sk-existing\n")
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--no-input"])
        assert result.exit_code == 0
        assert target.exists()
        env_content = env_path.read_text()
        assert "ANTHROPIC_API_KEY=sk-existing" in env_content
        assert "MATRIX_HOMESERVER" in env_content

    @pytest.mark.parametrize("matrix_server", ["mindroom.chat", "self-hosted"])
    @pytest.mark.parametrize(
        ("args", "answers"),
        [
            (("--no-input",), None),
            (("--provider", "openai"), "n\n"),
        ],
        ids=["no-input", "declined-overwrite"],
    )
    def test_init_keeping_existing_env_adds_dashboard_key(
        self,
        tmp_path: Path,
        matrix_server: str,
        args: tuple[str, ...],
        answers: str | None,
    ) -> None:
        """A kept `.env`, such as one `connect` wrote, gains a generated dashboard key and keeps pairing credentials."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        connect_env = (
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\n"
            "MINDROOM_LOCAL_CLIENT_ID=client-123\n"
            "MINDROOM_LOCAL_CLIENT_SECRET=secret-123\n"
        )
        env_path.write_text(connect_env, encoding="utf-8")

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", matrix_server, *args],
            input=answers,
        )

        assert result.exit_code == 0, result.output
        env_content = env_path.read_text(encoding="utf-8")
        assert env_content.startswith(connect_env)
        dashboard_keys = re.findall(r"^MINDROOM_API_KEY=(.*)$", env_content, flags=re.MULTILINE)
        assert len(dashboard_keys) == 1
        assert len(dashboard_keys[0]) >= 32
        assert env_path.stat().st_mode & 0o777 == 0o600
        # A MindRoom service already running without a key reads .env only at startup.
        output = normalize_console_output(result.output)
        assert f"Generated MINDROOM_API_KEY in {env_path}" in output
        assert "restart" in output

    def test_init_keeps_explicitly_empty_dashboard_key(self, tmp_path: Path) -> None:
        """An empty MINDROOM_API_KEY is the operator's open-access choice, so setup leaves it empty."""
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-existing\nMINDROOM_API_KEY=\n", encoding="utf-8")

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--no-input"],
        )

        assert result.exit_code == 0, result.output
        assert env_path.read_text(encoding="utf-8").startswith("OPENAI_API_KEY=sk-existing\nMINDROOM_API_KEY=\n")
        assert "Generated MINDROOM_API_KEY" not in normalize_console_output(result.output)

    @pytest.mark.parametrize(("exported", "generated"), [("exported-key", False), ("", True)], ids=["key", "blank"])
    def test_init_keeping_existing_env_leaves_exported_dashboard_key_alone(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        exported: str,
        generated: bool,
    ) -> None:
        """An exported key wins over `.env`, so setup writes no second key; an exported blank does not, so it does."""
        monkeypatch.setenv("MINDROOM_API_KEY", exported)
        target = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-existing\n", encoding="utf-8")

        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--no-input"],
        )

        assert result.exit_code == 0, result.output
        assert ("MINDROOM_API_KEY=" in env_path.read_text(encoding="utf-8")) is generated
        assert ("Generated MINDROOM_API_KEY" in normalize_console_output(result.output)) is generated

    @pytest.mark.parametrize(
        ("env_text", "process_env", "has_credential", "generated"),
        [
            ("OPENAI_API_KEY=sk-existing\n", {"MINDROOM_WORKER_BACKEND": "docker"}, False, True),
            (None, {"MINDROOM_WORKER_BACKEND": "docker"}, False, True),
            ("MINDROOM_API_KEY=\n", {"MINDROOM_WORKER_BACKEND": "docker"}, False, False),
            (
                "OPENAI_API_KEY=sk-existing\n",
                {"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_API_KEY": ""},
                False,
                True,
            ),
            ("OPENAI_API_KEY=sk-existing\n", {}, False, False),
            ("OPENAI_API_KEY=sk-existing\n", {"MINDROOM_WORKER_BACKEND": "docker"}, True, False),
        ],
        ids=["docker", "docker-without-env-file", "explicit-open", "exported-blank", "local-tools", "platform-auth"],
    )
    def test_run_protects_the_dashboard_api_from_dedicated_workers(
        self,
        tmp_path: Path,
        env_text: str | None,
        process_env: dict[str, str],
        has_credential: bool,
        generated: bool,
    ) -> None:
        """Worker shells can reach the primary, so a dashboard without any credential gets a key at startup."""
        env_path = tmp_path / ".env"
        if env_text is not None:
            env_path.write_text(env_text, encoding="utf-8")
        runtime_paths = constants_module.resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            process_env=process_env,
        )

        assert (
            config_cli.ensure_dashboard_api_key(
                runtime_paths,
                dashboard_has_credential=has_credential,
                non_loopback=False,
            )
            is generated
        )

        keys = (
            re.findall(r"^MINDROOM_API_KEY=(.*)$", env_path.read_text(encoding="utf-8"), flags=re.MULTILINE)
            if env_path.exists()
            else []
        )
        if generated:
            assert len(keys) == 1
            assert len(keys[0]) >= 32
            assert env_path.stat().st_mode & 0o777 == 0o600
        else:
            assert keys == ([""] if env_text == "MINDROOM_API_KEY=\n" else [])

    def test_init_no_input_self_hosted_defaults_to_openai_without_prompting(self, tmp_path: Path) -> None:
        """Self-hosted config init --no-input skips the provider prompt and uses OpenAI."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(
            app,
            ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--no-input"],
        )
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "openai"

    def test_init_openai_preset_uses_openai_models(self, tmp_path: Path) -> None:
        """Config init --provider openai prepopulates OpenAI defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openai"])
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "openai"
        assert config["models"]["default"]["id"] == CONFIG_INIT_MODEL_PRESETS["openai"].id
        assert config["models"]["default"]["context_window"] == CONFIG_INIT_MODEL_PRESETS["openai"].context_window
        assert "openai_sol" not in config["models"]
        assert "openai_luna" not in config["models"]

        config_text = target.read_text(encoding="utf-8")
        assert "# openai_sol:" in config_text
        assert f"#   id: {_OPENAI_GPT_SOL}" in config_text
        assert "# openai_luna:" in config_text
        assert f"#   id: {_OPENAI_GPT_LUNA}" in config_text
        assert "access_model" not in config
        assert config["administrators"] == [OWNER_MATRIX_USER_ID_PLACEHOLDER]
        assert config["room_defaults"] == {
            "join_policy": "invite",
            "listed": False,
            "invite_users": [OWNER_MATRIX_USER_ID_PLACEHOLDER],
            "admins": [OWNER_MATRIX_USER_ID_PLACEHOLDER],
        }

    def test_init_anthropic_preset_uses_anthropic_models(self, tmp_path: Path) -> None:
        """Config init --provider anthropic prepopulates Anthropic defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "anthropic"])
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "anthropic"
        assert config["models"]["default"]["id"] == "claude-sonnet-5-6"
        assert config["models"]["default"]["context_window"] == 1_000_000

        env_content = (tmp_path / ".env").read_text()
        assert "ANTHROPIC_API_KEY=your-anthropic-key-here" in env_content
        assert "# OPENAI_API_KEY=your-openai-key-here" in env_content

    def test_init_openrouter_preset_uses_openrouter_models(self, tmp_path: Path) -> None:
        """Config init --provider openrouter uses OpenRouter with Claude model."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "openrouter"])
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "openrouter"
        assert config["models"]["default"]["id"] == "anthropic/claude-sonnet-5.6"
        assert config["models"]["default"]["context_window"] == 1_000_000

    def test_init_azure_preset_uses_azure_openai_models(self, tmp_path: Path) -> None:
        """Config init --provider azure uses Azure OpenAI deployment defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "azure"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "azure"
        assert config["models"]["default"]["id"] == "your-azure-openai-deployment"
        assert "context_window" not in config["models"]["default"]

        env_content = (tmp_path / ".env").read_text()
        assert "AZURE_OPENAI_API_KEY=your-azure-openai-key-here" in env_content
        assert "AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com" in env_content
        assert (
            "# Optional: override the default Azure OpenAI API version.\n# AZURE_OPENAI_API_VERSION=2024-10-21"
            in env_content
        )
        assert "\nAZURE_OPENAI_API_VERSION=" not in env_content
        assert "\nOPENAI_API_KEY=" not in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content

        output = normalize_console_output(result.output)
        assert "Azure OpenAI" in output
        assert "deployment" in output

    def test_init_bedrock_claude_preset_uses_opus_model(self, tmp_path: Path) -> None:
        """Config init --provider bedrock_claude uses Amazon Bedrock Claude Opus defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "bedrock_claude"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "bedrock_claude"
        assert config["models"]["default"]["id"] == "anthropic.claude-opus-5-5"
        assert config["models"]["default"]["context_window"] == 1_000_000

        config_text = target.read_text(encoding="utf-8")
        assert "# fable:" in config_text
        assert "#   id: anthropic.claude-fable-5-1" in config_text
        assert "# sonnet:" in config_text
        assert "#   id: anthropic.claude-sonnet-5-5" in config_text
        assert "# haiku:" in config_text
        assert "#   id: anthropic.claude-haiku-5-5" in config_text

        env_content = (tmp_path / ".env").read_text()
        assert "AWS_REGION=us-east-1" in env_content
        assert "# AWS_ACCESS_KEY_ID=your-access-key-id" in env_content
        assert "# AWS_SECRET_ACCESS_KEY=your-secret-access-key" in env_content
        assert "# AWS_PROFILE=your-profile" in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content
        assert "\nOPENAI_API_KEY=" not in env_content

    @pytest.mark.parametrize("provider", ["bedrock", "aws_bedrock", "aws-bedrock", "bedrock-claude"])
    def test_init_rejects_bedrock_claude_provider_aliases(self, tmp_path: Path, provider: str) -> None:
        """Config init should expose only the canonical Bedrock Claude preset name."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", provider])
        assert result.exit_code == 1
        assert "Invalid --provider value" in normalize_console_output(result.output)

    def test_provider_env_template_uses_canonical_provider_env_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Provider .env templates should derive required keys from the canonical provider mapping."""
        monkeypatch.setattr(
            constants_module,
            "env_key_for_provider",
            lambda provider: "OPENAI_API_KEY" if provider == "openrouter" else None,
        )

        env_content = config_cli._provider_env_template("openrouter", None)

        assert "\nOPENAI_API_KEY=your-openai-key-here" in f"\n{env_content}"
        assert "\n# OPENROUTER_API_KEY=your-openrouter-key-here" in f"\n{env_content}"

    def test_config_init_claude_code_preset_runs_on_the_claude_subscription(self, tmp_path: Path) -> None:
        """Config init --provider claude_code writes Claude Code models and no API key."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "claude_code"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"] == {
            "default": {
                "provider": "claude_code",
                "id": "claude-sonnet-5-6",
                "display_name": "Claude Sonnet 5.6",
                "context_window": 200_000,
            },
            "opus": {
                "provider": "claude_code",
                "id": "claude-opus-5-6",
                "display_name": "Claude Opus 5.6",
                "context_window": 200_000,
            },
            "haiku": {
                "provider": "claude_code",
                "id": "claude-haiku-5-5",
                "display_name": "Claude Haiku 5.5",
                "context_window": 200_000,
            },
        }
        loaded_config = load_config_yaml(target)
        assert loaded_config.router.model == "haiku"
        assert loaded_config.defaults.thread_summary_model == "haiku"
        assert loaded_config.agents["mind"].model == "default"

        env_content = (tmp_path / ".env").read_text()
        assert "Run `claude auth login` as the user that runs MindRoom" in env_content
        assert "\nANTHROPIC_API_KEY=" not in env_content
        assert "claude auth login" in normalize_console_output(result.output)

    def test_init_codex_preset_uses_codex_models(self, tmp_path: Path) -> None:
        """Config init --provider codex uses Codex ChatGPT-login defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "codex"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"] == {
            "default": {
                "provider": "codex",
                "id": "gpt-6.2-sol",
                "display_name": "Sol",
                "context_window": 258_000,
                "extra_kwargs": {"reasoning_effort": "medium"},
            },
            "astra": {
                "provider": "codex",
                "id": "gpt-6.3-astra",
                "display_name": "Astra",
                "context_window": 258_000,
                "extra_kwargs": {"reasoning_effort": "medium"},
            },
            "luna": {
                "provider": "codex",
                "id": "gpt-6-luna",
                "display_name": "Luna",
                "context_window": 258_000,
                "extra_kwargs": {"reasoning_effort": "low"},
            },
        }
        loaded_config = load_config_yaml(target)
        assert loaded_config.router.model == "luna"
        assert loaded_config.defaults.thread_summary_model == "luna"
        assert loaded_config.agents["mind"].model == "default"

        env_content = (tmp_path / ".env").read_text()
        assert "Optional host fallback: run `codex login`" in env_content
        assert "# CODEX_HOME=~/.codex" in env_content
        assert "OPENAI_API_KEY=your-openai-key-here" not in env_content

    def test_init_kimi_preset_uses_kimi_models(self, tmp_path: Path) -> None:
        """Config init --provider kimi uses Kimi Code CLI login defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "kimi"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "kimi"
        assert config["models"]["default"]["id"] == CONFIG_INIT_MODEL_PRESETS["kimi"].id
        assert config["models"]["default"]["context_window"] == CONFIG_INIT_MODEL_PRESETS["kimi"].context_window

        env_content = (tmp_path / ".env").read_text()
        assert "Run `kimi` and `/login` before starting MindRoom." in env_content
        assert "# KIMI_CODE_HOME=~/.kimi-code" in env_content
        assert "OPENAI_API_KEY=your-openai-key-here" not in env_content

    @pytest.mark.parametrize("provider", ["kimi-code", "kimi_code"])
    def test_init_rejects_kimi_provider_aliases(self, tmp_path: Path, provider: str) -> None:
        """Config init should accept kimi as the provider preset without extra aliases."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", provider])
        assert result.exit_code == 1
        assert "Invalid --provider value" in normalize_console_output(result.output)

    @pytest.mark.parametrize("provider", ["openai-codex", "openai_codex", "c"])
    def test_init_rejects_openai_codex_provider_aliases(self, tmp_path: Path, provider: str) -> None:
        """Config init should accept codex as the provider preset without extra aliases."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", provider])
        assert result.exit_code == 1
        assert "Invalid --provider value" in normalize_console_output(result.output)

    def test_init_anthropic_preset_uses_anthropic_models_and_local_embedder(self, tmp_path: Path) -> None:
        """Config init --provider anthropic should only require the Anthropic API key."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "anthropic"])
        assert result.exit_code == 0

        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "anthropic"
        assert config["models"]["default"]["id"] == "claude-sonnet-5-6"
        assert config["models"]["default"]["context_window"] == 1_000_000
        assert config["memory"]["embedder"]["provider"] == "sentence_transformers"
        assert config["memory"]["embedder"]["config"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"

        env_content = (tmp_path / ".env").read_text()
        assert "ANTHROPIC_API_KEY=your-anthropic-key-here" in env_content
        assert "\n# OPENAI_API_KEY=your-openai-key-here" in env_content
        assert "\n# OPENROUTER_API_KEY=your-openrouter-key-here" in env_content

    def test_init_vertexai_claude_preset_uses_vertex_models(self, tmp_path: Path) -> None:
        """Config init --provider vertexai_claude uses Vertex AI Claude defaults."""
        target = tmp_path / "config.yaml"
        result = runner.invoke(app, ["config", "init", "--path", str(target), "--provider", "vertexai_claude"])
        assert result.exit_code == 0
        config = yaml.safe_load(target.read_text())
        assert config["models"]["default"]["provider"] == "vertexai_claude"
        assert config["models"]["default"]["id"] == "claude-sonnet-5-6"
        assert config["models"]["default"]["context_window"] == 1_000_000

        env_content = (tmp_path / ".env").read_text()
        assert "ANTHROPIC_VERTEX_PROJECT_ID=your-gcp-project-id" in env_content
        assert "CLOUD_ML_REGION=global" in env_content


# ---------------------------------------------------------------------------
# mindroom config migrate
# ---------------------------------------------------------------------------


def _old_config_init_mind_memory_config(knowledge_path: str) -> str:
    return f"""\
# MindRoom Configuration
# Generated by: mindroom config init
# Keep this hand-written comment.

models:
  default:
    provider: openai
    id: gpt-6-astra

agents:
  assistant:
    display_name: Assistant
    role: A helpful general-purpose assistant
    model: default
    rooms:
      - lobby
    accept_invites: true
    tools: []
    instructions:
      - Be helpful and conversational
  mind:
    display_name: Mind
    role: Personal assistant with persistent file-based identity and memory
    model: default
    include_default_tools: false
    memory_backend: file
    rooms:
      - personal
    accept_invites: true
    context_files:
      - SOUL.md
      - AGENTS.md
      - USER.md
      - IDENTITY.md
      - TOOLS.md
      - HEARTBEAT.md
    knowledge_bases:
      - mind_memory
    tools:
      - shell
      - coding
      - duckduckgo
      - website
      - browser
      - scheduler
      - matrix_message
      - thread_tags
    skills:
      - mindroom-docs
    instructions:
      - You wake up fresh each session with no memory of previous conversations. Your context files are already loaded into your system prompt.
      - Important long-term context is persisted by the configured MindRoom memory backend. If something must be preserved exactly, write or update the relevant file directly.
      - MEMORY.md is curated long-term memory; daily files are short-lived notes and logs.
      - Ask before external or destructive actions.
      - Before answering prior-history questions, search memory files first when a knowledge base is configured.

router:
  model: default
  accept_invites: true

room_defaults:
  join_policy: invite
  listed: false

knowledge_bases:
  mind_memory:
    path: {knowledge_path}
    watch: true

# File-based memory requires no external LLM, and starter configs use a local embedder for knowledge indexing.
memory:
  backend: file
  embedder:
    provider: sentence_transformers
    config:
      model: sentence-transformers/all-MiniLM-L6-v2
  file:
    max_entrypoint_lines: 200
  auto_flush:
    enabled: true

defaults:
  tools:
    - scheduler
  markdown: true
"""


class TestConfigMigrate:
    """Tests for `mindroom config migrate`."""

    def test_migrate_leaves_retired_starter_memory_unchanged(self, tmp_path: Path) -> None:
        """The access command must no longer rewrite retired starter memory settings."""
        cfg = tmp_path / "config.yaml"
        original = _old_config_init_mind_memory_config("./mindroom_data/agents/mind/workspace/memory")
        cfg.write_text(original, encoding="utf-8")

        result = runner.invoke(app, ["config", "migrate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "No migrations applied" in normalize_console_output(result.output)
        assert cfg.read_text(encoding="utf-8") == original

    def test_migrate_applies_access_migration_and_creates_backup(self, tmp_path: Path) -> None:
        """The explicit command must use the same validated access migration as config loading."""
        cfg = tmp_path / "config.yaml"
        original = "authorization:\n  global_users:\n    - '@owner:example.com'\n"
        cfg.write_text(original, encoding="utf-8")

        result = runner.invoke(app, ["config", "migrate", "--path", str(cfg)])

        output = normalize_console_output(result.output)
        assert result.exit_code == 0
        assert "membership access schema" in output
        migrated = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        assert migrated["administrators"] == ["@owner:example.com"]
        assert "authorization" not in migrated
        backup = cfg.with_name(f"{cfg.name}.pre-membership-access")
        assert backup.read_text(encoding="utf-8") == original

    def test_migrate_rejects_access_migration_with_include_without_writing(self, tmp_path: Path) -> None:
        """The explicit command must error on composed access config before any write."""
        cfg = tmp_path / "config.yaml"
        authorization = tmp_path / "authorization.yaml"
        config_text = "authorization: !include authorization.yaml\n"
        authorization_text = "global_users:\n  - '@owner:example.com'\n"
        cfg.write_text(config_text, encoding="utf-8")
        authorization.write_text(authorization_text, encoding="utf-8")

        result = runner.invoke(app, ["config", "migrate", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "does not support !include" in normalize_console_output(result.output)
        assert cfg.read_text(encoding="utf-8") == config_text
        assert authorization.read_text(encoding="utf-8") == authorization_text
        assert not cfg.with_name(f"{cfg.name}.pre-membership-access").exists()

    def test_migrate_prints_the_config_path_whole_on_one_line(self, narrow_markup_dir: Path) -> None:
        """A missing config fails, and the missing-config and updated-config lines print a markup-like, long path whole."""
        cfg = narrow_markup_dir / "config.yaml"
        migrate = ["config", "migrate", "--path", str(cfg)]

        missing = runner.invoke(app, migrate)
        cfg.write_text("authorization:\n  global_users:\n    - '@owner:example.com'\n", encoding="utf-8")
        migrated = runner.invoke(app, migrate).output.splitlines()

        assert missing.exit_code == 1
        assert f"No config file found at: {cfg}" in missing.output.splitlines()
        assert f"Config updated: {cfg}" in migrated


# ---------------------------------------------------------------------------
# mindroom config show
# ---------------------------------------------------------------------------


class TestConfigShow:
    """Tests for `mindroom config show`."""

    def test_show_existing_config(self, tmp_path: Path) -> None:
        """Config show --raw prints file contents."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents:\n  test:\n    display_name: Test\n")
        result = runner.invoke(app, ["config", "show", "--path", str(cfg), "--raw"])
        assert result.exit_code == 0
        assert "agents:" in result.output

    @pytest.mark.parametrize("found_by", ["path", "environment"])
    def test_show_and_path_never_read_the_env_file_beside_the_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        found_by: str,
    ) -> None:
        """An unreadable `.env` must not block inspecting the config it sits beside, however it was found."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\n")
        (tmp_path / ".env").write_bytes(b"\xff\xfe broken\n")
        if found_by == "environment":
            monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(cfg))
        path_args = ["--path", str(cfg)] if found_by == "path" else []

        shown = runner.invoke(app, ["config", "show", *path_args, "--raw"])
        resolved = runner.invoke(app, ["config", "path", *path_args], terminal_width=200)

        assert shown.exit_code == 0, shown.output
        assert shown.output == "agents: {}\n"
        assert resolved.exit_code == 0, resolved.output
        assert f"Resolved config path: {cfg.resolve()} (exists)" in normalize_console_output(resolved.output)

    def test_show_missing_config(self, tmp_path: Path) -> None:
        """Config show exits 1 when config is missing."""
        missing = tmp_path / "nonexistent.yaml"
        result = runner.invoke(app, ["config", "show", "--path", str(missing)])
        assert result.exit_code == 1
        assert "No config file found" in result.output

    def test_show_missing_config_lists_explicit_path_first(self, tmp_path: Path) -> None:
        """Config show should render the explicit missing path as the first search location."""
        missing = tmp_path / "nonexistent.yaml"
        result = runner.invoke(app, ["config", "show", "--path", str(missing)], terminal_width=200)

        assert result.exit_code == 1
        output = normalize_console_output(result.output)
        assert str(missing.resolve()) in output
        assert output.index(str(missing.resolve())) < output.index(str(Path("config.yaml").resolve()))

    def test_show_invalid_utf8_config(self, tmp_path: Path) -> None:
        """Config show should report unreadable config text cleanly."""
        cfg = tmp_path / "config.yaml"
        cfg.write_bytes(b"\xff\xfe\x00\x00")

        result = runner.invoke(app, ["config", "show", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Could not read configuration text" in result.output

    def test_show_os_error_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Config show should report OS-level read failures cleanly."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\n")

        def raise_permission_error(_self: Path, *_args: object, **_kwargs: object) -> str:
            msg = "permission denied"
            raise PermissionError(msg)

        monkeypatch.setattr(Path, "read_text", raise_permission_error)

        result = runner.invoke(app, ["config", "show", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Could not load configuration" in result.output
        assert "permission denied" in result.output


# ---------------------------------------------------------------------------
# mindroom config edit
# ---------------------------------------------------------------------------


class TestConfigEdit:
    """Tests for `mindroom config edit`."""

    def test_edit_missing_config(self, tmp_path: Path) -> None:
        """Config edit exits 1 when config is missing."""
        missing = tmp_path / "nonexistent.yaml"
        result = runner.invoke(app, ["config", "edit", "--path", str(missing)])
        assert result.exit_code == 1
        assert "No config file found" in result.output

    def test_edit_opens_editor(self, tmp_path: Path) -> None:
        """Config edit invokes subprocess.run with the editor."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}")
        with patch("mindroom.cli.config.subprocess.run") as mock_run:
            mock_run.return_value = None
            result = runner.invoke(app, ["config", "edit", "--path", str(cfg)])
            assert result.exit_code == 0
            mock_run.assert_called_once()


# ---------------------------------------------------------------------------
# mindroom config validate
# ---------------------------------------------------------------------------


class TestConfigValidate:
    """Tests for `mindroom config validate`."""

    def test_validate_valid_config(self, tmp_path: Path) -> None:
        """Config validate reports success for a valid config."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])
        assert result.exit_code == 0
        assert "valid" in result.output.lower()

    def test_validate_prints_room_names_as_written(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The summary prints configured room names verbatim on one line, even ones that look like Rich markup."""
        monkeypatch.setattr(config_cli.console, "_width", 80)
        long_room = "a-room-name-long-enough-to-push-the-summary-line-past-eighty-columns"
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: ollama\n    id: gemma4\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            f'    rooms: ["[/fast]", "[bold]lobby", ":fire:", "{long_room}"]\n'
            "router:\n  model: default\n",
        )

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0, result.output
        assert f"  Rooms:  4 (:fire:, [/fast], [bold]lobby, {long_room})" in result.output.splitlines()

    def test_validate_prints_a_rejected_key_that_looks_like_markup_as_written(self, tmp_path: Path) -> None:
        """A validation error quotes the config key it rejects verbatim, even one that looks like Rich markup."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: ollama\n    id: gemma4\n"
            '  "[/fast]":\n    provider: ollama\n    id: gemma4\n'
            "router:\n  model: default\n",
        )

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 1, result.output
        assert "rename models.[/fast] and update every reference" in normalize_console_output(result.output)

    def test_validate_fails_on_an_automation_no_plugin_provides(self, tmp_path: Path) -> None:
        """A plugin automation name that no loaded plugin registers fails validation with its location."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "    automations:\n      - {name: weekly_digest, cron: '0 9 * * 1'}\n"
            "router:\n  model: default\n",
        )
        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])
        assert result.exit_code == 1
        assert "agents.assistant.automations: 'weekly_digest' is not provided by any loaded plugin" in " ".join(
            result.output.split(),
        )

    def test_validate_missing_file(self, tmp_path: Path) -> None:
        """Config validate exits 1 when file is missing."""
        missing = tmp_path / "nonexistent.yaml"
        result = runner.invoke(app, ["config", "validate", "--path", str(missing)])
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_validate_invalid_config(self, tmp_path: Path) -> None:
        """Config validate shows friendly errors for invalid config."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: not_a_dict\n")
        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])
        assert result.exit_code == 1
        assert "Issues found" in result.output

    def test_validate_invalid_plugin_manifest_name(self, tmp_path: Path) -> None:
        """Config validate should report plugin manifest validation failures cleanly."""
        plugin_root = tmp_path / "plugins" / "bad-name"
        plugin_root.mkdir(parents=True)
        (plugin_root / "mindroom.plugin.json").write_text(
            json.dumps({"name": "BadName", "tools_module": None, "skills": []}),
            encoding="utf-8",
        )
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n"
            "plugins:\n  - ./plugins/bad-name\n",
        )

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Invalid plugin name" in result.output

    def test_validate_malformed_plugin_manifest(self, tmp_path: Path) -> None:
        """Config validate should report malformed plugin manifests cleanly."""
        plugin_root = tmp_path / "plugins" / "bad-manifest"
        plugin_root.mkdir(parents=True)
        (plugin_root / "mindroom.plugin.json").write_text(
            json.dumps({"name": "good_plugin", "tools_module": 123, "skills": []}),
            encoding="utf-8",
        )
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n"
            "plugins:\n  - ./plugins/bad-manifest\n",
        )

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Plugin tools_module must be a string" in result.output

    def test_validate_rejects_missing_plugin_path(self, tmp_path: Path) -> None:
        """Config validate should stay strict about missing plugin paths."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n"
            "plugins:\n  - ./plugins/this-plugin-does-not-exist\n",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Configured plugin path does not exist" in result.output

    def test_validate_invalid_utf8_config(self, tmp_path: Path) -> None:
        """Config validate should report unreadable config text cleanly."""
        cfg = tmp_path / "config.yaml"
        cfg.write_bytes(b"\xff\xfe\x00\x00")

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Could not read configuration text" in result.output

    def test_validate_accepts_file_based_api_key_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Config validate does not warn when provider secrets are supplied via *_FILE."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        secret_file = tmp_path / "openai_key"
        secret_file.write_text("sk-test", encoding="utf-8")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY_FILE", str(secret_file))

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" not in result.output

    @pytest.mark.parametrize("key_source", ["config", "dashboard"])
    def test_validate_skips_shared_key_for_models_with_their_own_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        key_source: str,
    ) -> None:
        """Config validate does not ask for a shared key that every model of the provider replaces."""
        cfg = tmp_path / "config.yaml"
        storage = tmp_path / "storage"
        own_key = "    api_key: sk-config\n" if key_source == "config" else ""
        cfg.write_text(
            "models:\n"
            f"  default:\n    provider: openai\n    id: gpt-6-astra\n{own_key}"
            f"  azure:\n    provider: azure\n    id: deployment\n{own_key}"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        if key_source == "dashboard":
            _save_dashboard_model_key(cfg, storage, "default")
            _save_dashboard_model_key(cfg, storage, "azure")
        for env_key in ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
            monkeypatch.delenv(env_key, raising=False)
            monkeypatch.delenv(f"{env_key}_FILE", raising=False)

        result = _invoke_with_runtime(["config", "validate", "--path", str(cfg)], cfg, storage_path=storage)
        output = normalize_console_output(result.output)

        assert "azure: Set AZURE_OPENAI_ENDPOINT (models: azure)" in output
        assert "Set AZURE_OPENAI_API_KEY" not in output
        assert "Set OPENAI_API_KEY" not in output

    def test_validate_warns_for_missing_vertexai_claude_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Config validate should warn about missing Vertex AI project settings."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: vertexai_claude\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID_FILE", raising=False)
        monkeypatch.delenv("CLOUD_ML_REGION", raising=False)
        monkeypatch.delenv("CLOUD_ML_REGION_FILE", raising=False)

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" in result.output
        assert "ANTHROPIC_VERTEX_PROJECT_ID" in result.output
        assert "CLOUD_ML_REGION" in result.output

    @pytest.mark.parametrize(
        ("models", "missing"),
        [
            # Any provider spelling config load accepts gets its route's checks, under the route's name.
            (
                {"default": ModelConfig(provider="VertexAI-Claude", id="claude-sonnet-5-6")},
                [
                    ("vertexai_claude", "ANTHROPIC_VERTEX_PROJECT_ID", ("default",)),
                    ("vertexai_claude", "CLOUD_ML_REGION", ("default",)),
                ],
            ),
            (
                {"default": ModelConfig(provider="Azure", id="deployment")},
                [("azure", "AZURE_OPENAI_API_KEY", ("default",)), ("azure", "AZURE_OPENAI_ENDPOINT", ("default",))],
            ),
            (
                {
                    "default": ModelConfig(provider="azure", id="deployment", api_key="sk-own"),
                    "shared": ModelConfig(provider=" AZURE ", id="deployment"),
                },
                [
                    ("azure", "AZURE_OPENAI_API_KEY", ("shared",)),
                    ("azure", "AZURE_OPENAI_ENDPOINT", ("default", "shared")),
                ],
            ),
            (
                {"default": ModelConfig(provider="Bedrock-Claude", id="claude")},
                [("bedrock_claude", "AWS_REGION", ("default",))],
            ),
            (
                {"default": ModelConfig(provider="Gemini", id="gemini-3.8-flash")},
                [("google", "GOOGLE_API_KEY", ("default",))],
            ),
            # One model's own region or profile does not supply another model's.
            (
                {
                    "default": ModelConfig(provider="bedrock_claude", id="claude"),
                    "regional": ModelConfig(provider="Bedrock-Claude", id="claude", extra_kwargs={"aws_region": "eu"}),
                },
                [("bedrock_claude", "AWS_REGION", ("default",))],
            ),
            (
                {
                    "default": ModelConfig(provider="bedrock_claude", id="claude"),
                    "profiled": ModelConfig(provider="BEDROCK_CLAUDE", id="claude", extra_kwargs={"aws_profile": "p"}),
                },
                [("bedrock_claude", "AWS_REGION", ("default",))],
            ),
            # A model's own endpoint or project and region need no variable, at either level of its settings.
            (
                {
                    "default": ModelConfig(
                        provider="Azure",
                        id="deployment",
                        api_key="sk-own",
                        extra_kwargs={"azure_endpoint": "https://own.openai.azure.com"},
                    ),
                },
                [],
            ),
            (
                {
                    "default": ModelConfig(
                        provider="VertexAI-Claude",
                        id="claude-sonnet-5-6",
                        extra_kwargs={"project_id": "own-project", "region": "us-east5"},
                    ),
                },
                [],
            ),
            (
                {
                    "default": ModelConfig(
                        provider="AZURE",
                        id="deployment",
                        api_key="sk-own",
                        extra_kwargs={"client_params": {"base_url": "https://gateway.example/openai"}},
                    ),
                },
                [],
            ),
            # An Ollama model that names no server reaches the local default one, so it needs no OLLAMA_HOST.
            ({"default": ModelConfig(provider="Ollama", id="gemma4")}, []),
            (
                {
                    "default": ModelConfig(
                        provider="Azure",
                        id="deployment",
                        api_key="sk-own",
                        extra_kwargs={"azure_endpoint": "https://own.openai.azure.com"},
                    ),
                    "endpointless": ModelConfig(provider="azure", id="deployment", api_key="sk-own"),
                },
                [("azure", "AZURE_OPENAI_ENDPOINT", ("endpointless",))],
            ),
            (
                {
                    "default": ModelConfig(
                        provider="VertexAI-Claude",
                        id="claude-sonnet-5-6",
                        extra_kwargs={"project_id": "own-project", "region": "us-east5"},
                    ),
                    "client": ModelConfig(
                        provider="vertexai-claude",
                        id="claude-sonnet-5-6",
                        extra_kwargs={"client_params": {"project_id": "own-project", "region": "us-east5"}},
                    ),
                    "regional": ModelConfig(
                        provider="vertexai_claude",
                        id="claude-sonnet-5-6",
                        extra_kwargs={"region": "us-east5"},
                    ),
                },
                [("vertexai_claude", "ANTHROPIC_VERTEX_PROJECT_ID", ("regional",))],
            ),
        ],
        ids=[
            "vertex-spelling",
            "azure-spelling",
            "azure-spellings-with-own-key",
            "bedrock-spelling",
            "gemini-spelling",
            "bedrock-region",
            "bedrock-profile",
            "azure-endpoint",
            "vertex-project-and-region",
            "azure-base-url",
            "ollama-default-server",
            "mixed-azure-endpoints",
            "mixed-vertex-settings",
        ],
    )
    def test_validate_names_each_model_s_missing_route_variables(
        self,
        tmp_path: Path,
        models: dict[str, ModelConfig],
        missing: list[tuple[str, str, tuple[str, ...]]],
    ) -> None:
        """A route's variable is missing for each model that sets no value of its own, in any provider spelling."""
        runtime_paths = constants_module.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            process_env={},
        )
        config = Config(models=models, router=RouterConfig(model="default"))

        assert config_cli.find_missing_env_variables(config, runtime_paths) == missing

    def test_validate_asks_for_the_shared_key_of_a_model_whose_dashboard_key_cannot_be_read(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A model whose credential lookup fails needs its shared key; a model with a key in config still does not."""
        model_uses_own_credential = provider_credentials.model_uses_own_credential

        def unreadable_store(name: str, model: ModelConfig, runtime_paths: constants_module.RuntimePaths) -> bool:
            if name == "dashboard":
                raise OSError
            return model_uses_own_credential(name, model, runtime_paths)

        monkeypatch.setattr(provider_credentials, "model_uses_own_credential", unreadable_store)
        runtime_paths = constants_module.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            process_env={},
        )
        endpoint = {"azure_endpoint": "https://own.openai.azure.com"}
        config = Config(
            models={
                "default": ModelConfig(provider="Azure", id="deployment", api_key="sk-own", extra_kwargs=endpoint),
                "dashboard": ModelConfig(provider="azure", id="deployment", extra_kwargs=endpoint),
            },
            router=RouterConfig(model="default"),
        )

        assert config_cli.find_missing_env_variables(config, runtime_paths) == [
            ("azure", "AZURE_OPENAI_API_KEY", ("dashboard",)),
        ]

    @pytest.mark.parametrize("service", ["openai", "OPENAI_API_KEY"])
    def test_validate_takes_a_shared_key_saved_in_the_dashboard(self, tmp_path: Path, service: str) -> None:
        """A shared key the dashboard saved, under the provider's name or its variable's, supplies that route only."""
        runtime_paths = constants_module.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        )
        get_runtime_shared_credentials_manager(runtime_paths).save_credentials(
            service,
            {"api_key": "sk-dashboard", "_source": "ui"},
        )
        endpoint = {"azure_endpoint": "https://own.openai.azure.com"}
        config = Config(
            models={
                "default": ModelConfig(provider="openai", id="gpt-6-astra"),
                "azure": ModelConfig(provider="azure", id="deployment", extra_kwargs=endpoint),
            },
            router=RouterConfig(model="default"),
        )

        assert config_cli.find_missing_env_variables(config, runtime_paths) == [
            ("azure", "AZURE_OPENAI_API_KEY", ("azure",)),
        ]
        assert missing_model_api_key_provider(config, runtime_paths, "default") is None

    @pytest.mark.parametrize("provider", ["gemini", "Gemini"])
    def test_validate_names_the_google_key_for_a_gemini_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        provider: str,
    ) -> None:
        """Config validate asks for GOOGLE_API_KEY, under the route's name, for a ``gemini`` model in any letter case."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            f"models:\n  default:\n    provider: {provider}\n    id: gemini-3.8-flash\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY_FILE", raising=False)

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "google: Set GOOGLE_API_KEY (models: default)" in normalize_console_output(result.output)

    def test_validate_warns_for_missing_bedrock_claude_region(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Config validate should warn about missing Bedrock region settings."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: bedrock_claude\n    id: anthropic.claude-opus-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE_FILE", raising=False)

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" in result.output
        assert "bedrock_claude" in result.output
        assert "AWS_REGION" in result.output

    def test_validate_accepts_bedrock_claude_region_in_extra_kwargs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Config validate should accept Bedrock region configured on the model."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n"
            "  default:\n"
            "    provider: bedrock_claude\n"
            "    id: anthropic.claude-opus-5\n"
            "    extra_kwargs:\n"
            "      aws_region: us-west-2\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE_FILE", raising=False)

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" not in result.output

    def test_validate_accepts_bedrock_claude_profile_in_extra_kwargs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Config validate should accept a Bedrock AWS profile without explicit region."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n"
            "  default:\n"
            "    provider: bedrock_claude\n"
            "    id: anthropic.claude-opus-5\n"
            "    extra_kwargs:\n"
            "      aws_profile: dev-profile\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.delenv("AWS_PROFILE_FILE", raising=False)

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" not in result.output

    def test_validate_accepts_bedrock_claude_profile_from_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Config validate should accept Bedrock AWS_PROFILE without explicit region."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: bedrock_claude\n    id: anthropic.claude-opus-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_FILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION_FILE", raising=False)
        monkeypatch.setenv("AWS_PROFILE", "dev-profile")

        result = runner.invoke(app, ["config", "validate", "--path", str(cfg)])

        assert result.exit_code == 0
        assert "Missing environment variables" not in result.output

    def test_validate_uses_active_config_sibling_env_from_exported_config_path(self, tmp_path: Path) -> None:
        """Config validate should honor the sibling .env of the exported active config path."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n",
        )
        (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

        result = runner.invoke(app, ["config", "validate"], env={"MINDROOM_CONFIG_PATH": str(cfg)})

        assert result.exit_code == 0
        assert "Missing environment variables" not in result.output


@pytest.mark.parametrize(
    "command",
    [["config", "init", "--no-input"], ["config", "migrate"], ["config", "validate"]],
    ids=["init", "migrate", "validate"],
)
def test_a_non_utf8_env_file_names_itself_and_the_fix(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    """A `.env` saved in another encoding stops the command with an error naming the file whole, not a traceback."""
    env_path = narrow_markup_dir / ".env"
    env_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-16")
    monkeypatch.setattr(sys, "argv", ["mindroom", *command, "--path", str(narrow_markup_dir / "config.yaml")])

    with pytest.raises(SystemExit) as exited:
        cli_main()

    assert exited.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(
        line.startswith(f"Error: {env_path.resolve()} is not UTF-8 text") and "save it as UTF-8" in line
        for line in lines
    ), lines


def test_a_utf8_bom_env_file_keeps_its_first_variable(tmp_path: Path) -> None:
    """A `.env` saved as UTF-8 with a byte order mark reads its first variable, and setup never adds a second one."""
    target = tmp_path / "config.yaml"
    env_path = tmp_path / ".env"
    env_path.write_text("MINDROOM_API_KEY=dashboard-existing\nOPENAI_API_KEY=sk-existing\n", encoding="utf-8-sig")
    original = env_path.read_bytes()

    result = runner.invoke(
        app,
        ["config", "init", "--path", str(target), "--matrix-server", "self-hosted", "--no-input"],
    )

    assert result.exit_code == 0, result.output
    assert env_path.read_bytes().startswith(original)
    assert "Generated MINDROOM_API_KEY" not in normalize_console_output(result.output)
    runtime_paths = constants_module.resolve_runtime_paths(
        config_path=target,
        process_env={"MINDROOM_API_KEY": "dashboard-existing", "OPENAI_API_KEY": "sk-existing"},
    )
    assert runtime_paths.env_file_values["MINDROOM_API_KEY"] == "dashboard-existing"
    # The service reads `.env`, which already holds both keys this shell exports, so it saves neither.
    assert _shell_service_keys(runtime_paths) == {}


# ---------------------------------------------------------------------------
# mindroom config path
# ---------------------------------------------------------------------------


class TestConfigPath:
    """Tests for `mindroom config path`."""

    def test_path_shows_location(self) -> None:
        """Config path prints the resolved config location."""
        result = runner.invoke(app, ["config", "path"])
        assert result.exit_code == 0
        assert "Resolved config path" in result.output

    def test_path_with_explicit_path_lists_that_path_first(self, tmp_path: Path) -> None:
        """Config path should render the explicit path as the first search location."""
        missing = tmp_path / "missing.yaml"
        result = runner.invoke(app, ["config", "path", "--path", str(missing)], terminal_width=200)

        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert str(missing.resolve()) in output
        assert output.index(str(missing.resolve())) < output.index(str(Path("config.yaml").resolve()))


# ---------------------------------------------------------------------------
# run command first-run setup
# ---------------------------------------------------------------------------


class TestRunFirstRunSetup:
    """`mindroom run` in a terminal creates a hosted starter config, pairs, and starts in one command."""

    @pytest.fixture(autouse=True)
    def _interactive_terminal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mindroom.cli.setup_detection import DetectionSnapshot, KeyCheckResult  # noqa: PLC0415

        monkeypatch.setattr("mindroom.cli.main.terminal_is_interactive", lambda: True)
        # Isolate first-run tests from the developer machine's CLIs, local Ollama, and live API key checks.
        monkeypatch.setattr(
            "mindroom.cli.setup_detection.detect_available_providers",
            lambda _runtime_paths, **_kwargs: DetectionSnapshot(),
        )
        monkeypatch.setattr(
            "mindroom.cli.setup_detection.detect_single_provider",
            lambda _preset, _runtime_paths, **_kwargs: None,
        )
        monkeypatch.setattr(
            "mindroom.cli.setup_detection.verify_provider_api_key",
            lambda _preset, _api_key, **_kwargs: KeyCheckResult(status="valid"),
        )
        # On a platform without a service manager, first-run setup starts MindRoom in the terminal without asking.
        monkeypatch.setattr(
            "mindroom.cli.service._get_service_manager",
            Mock(side_effect=RuntimeError("Unsupported platform")),
        )
        # A login service setup saves every exported provider and dashboard key, so none may leak in from the developer's shell.
        for env_key in constants_module.PROVIDER_ENV_KEYS.values():
            monkeypatch.delenv(env_key, raising=False)
            monkeypatch.delenv(f"{env_key}_FILE", raising=False)
        for name in (
            "COPILOT_GITHUB_TOKEN",
            "COPILOT_GITHUB_TOKEN_FILE",
            "MINDROOM_API_KEY",
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY",
            "MATRIX_HOMESERVER",
            "MATRIX_REGISTRATION_TOKEN",
            "MATRIX_REGISTRATION_SHARED_SECRET",
            "MATRIX_REGISTRATION_SHARED_SECRET_FILE",
            "MINDROOM_PROVISIONING_URL",
            "MINDROOM_LOCAL_CLIENT_ID",
            "MINDROOM_LOCAL_CLIENT_SECRET",
        ):
            monkeypatch.delenv(name, raising=False)

    @staticmethod
    def _invoke_run(
        config_path: Path,
        answers: str,
        *,
        env: dict[str, str] | None = None,
        args: tuple[str, ...] = ("--no-api",),
    ) -> tuple[object, list[constants_module.RuntimePaths], list[constants_module.RuntimePaths]]:
        paired: list[constants_module.RuntimePaths] = []
        started: list[constants_module.RuntimePaths] = []

        def fake_pair(runtime_paths: constants_module.RuntimePaths, **_kwargs: object) -> None:
            paired.append(runtime_paths)

        async def fake_run(*, config_path: Path | None, storage_path: Path | None, **_kwargs: object) -> None:
            started.append(activate_cli_runtime(config_path, storage_path=storage_path))

        with (
            patch("mindroom.cli.connect.pair_local_install", side_effect=fake_pair),
            patch("mindroom.api.startup_probes.serve_startup_probes", return_value=nullcontext()),
            patch("mindroom.cli.main._run", side_effect=fake_run),
        ):
            result = _invoke_with_runtime(["run", *args], config_path, input=answers, env=env)
        return result, paired, started

    def test_prompts_writes_hosted_config_with_hidden_key_then_pairs_and_starts(self, tmp_path: Path) -> None:
        """A new user answers the provider and key prompts, and the same process pairs and starts."""
        config_path = tmp_path / "home" / "config.yaml"
        env_path = config_path.parent / ".env"
        typed_key = "sk-first-run-dummy-123"

        result, paired, started = self._invoke_run(config_path, f"\nopenai\n{typed_key}\n")

        assert result.exit_code == 0, result.output
        assert "Welcome to MindRoom" in result.output
        assert "Which Matrix server should your agents connect to?" in result.output
        assert "Own Matrix server? Press Ctrl+C" not in result.output
        assert "Which model provider should your agents use?" in result.output
        assert "API key" in result.output
        assert typed_key not in result.output
        assert config_path.is_file()
        content = config_path.read_text(encoding="utf-8")
        assert "provider: openai" in content
        assert yaml.safe_load(content)["matrix_space"]["include_personal_rooms"] is True
        env_content = env_path.read_text(encoding="utf-8")
        assert f"OPENAI_API_KEY={typed_key}\n" in env_content
        assert "your-openai-key-here" not in env_content
        assert "MINDROOM_PROVISIONING_URL=https://mindroom.chat" in env_content
        key = dotenv_values(env_path).get("MINDROOM_CREDENTIALS_ENCRYPTION_KEY")
        assert key is not None
        assert len(decode_credentials_encryption_key(key)) == 32
        assert env_path.stat().st_mode & 0o777 == 0o600
        assert "Missing environment variables" not in result.output
        # Pairing and startup both see the files written by first-run setup.
        assert len(paired) == 1
        assert paired[0].config_path == config_path.resolve()
        assert paired[0].env_value("MINDROOM_PROVISIONING_URL") == "https://mindroom.chat"
        assert len(started) == 1
        assert started[0].env_value("OPENAI_API_KEY") == typed_key

    def test_first_run_keeps_read_only_env_without_an_encryption_key(self, tmp_path: Path) -> None:
        """First-run setup can write config without changing an existing read-only .env."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        original = (
            "MATRIX_HOMESERVER=https://mindroom.chat\nMATRIX_SERVER_NAME=mindroom.chat\n"
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\nMINDROOM_NAMESPACE=\nMATRIX_REGISTRATION_TOKEN=\n"
        )
        env_path.write_text(original, encoding="utf-8")
        env_path.chmod(0o444)

        result, _, started = self._invoke_run(
            config_path,
            "\n",
            args=("--no-api", "--provider", "codex"),
        )

        assert result.exit_code == 0, result.output
        assert config_path.is_file()
        assert len(started) == 1
        assert env_path.read_text(encoding="utf-8") == original
        assert "Matrix account sign-in needs" in normalize_console_output(result.output)

    @staticmethod
    def _service_manager(
        monkeypatch: pytest.MonkeyPatch,
        *,
        available: bool = True,
        installed: bool = False,
    ) -> Mock:
        manager = Mock(spec=ServiceManager)
        manager.description = "systemd user service"
        manager.is_available.return_value = available
        manager.get_service_status.return_value = ServiceStatus(installed=installed, running=installed)
        manager.check_uv_installed.return_value = (True, Path("/usr/bin/uv"))
        manager.install_service.return_value = InstallResult(success=True, message="Installed and started")
        manager.get_log_command.return_value = "journalctl --user -u mindroom -f"
        manager.get_service_environment.return_value = {}
        monkeypatch.setattr("mindroom.cli.service._get_service_manager", lambda: manager)
        return manager

    def test_first_run_installs_the_login_service_by_default_instead_of_running_here(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bare Enter after pairing hands the new setup to a started login service and returns to the shell.

        The hint after it names a markup-like, long `.env` path whole, without raising.
        """
        config_path = narrow_markup_dir / "config.yaml"
        manager = self._service_manager(monkeypatch)

        result, paired, started = self._invoke_run(config_path, "\ncodex\n\n", args=())

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Run MindRoom in the background and start it at login (systemd user service)? [Y/n]" in output
        assert "Service Installed" in output
        assert "Dashboard: http://localhost:8765" in output
        env_path = (narrow_markup_dir / ".env").resolve()
        assert f"After editing {env_path}, run mindroom service restart." in result.output.splitlines()
        assert len(paired) == 1
        assert started == []
        manager.install_service.assert_called_once()

    @pytest.mark.parametrize("exported", ["", "your-openai-key-here"])
    def test_first_run_service_keeps_a_typed_key_over_an_unset_shell_value(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        exported: str,
    ) -> None:
        """A blank or placeholder export is not a key, so the service setup never writes it over the typed one."""
        config_path = tmp_path / "config.yaml"
        self._service_manager(monkeypatch)

        result, _paired, started = self._invoke_run(
            config_path,
            "\nopenai\nsk-typed\n\n",
            env={"OPENAI_API_KEY": exported, "ANTHROPIC_API_KEY": exported and "your-anthropic-key-here"},
            args=(),
        )

        assert result.exit_code == 0, result.output
        assert "Saved" not in result.output
        assert "OPENAI_API_KEY=sk-typed\n" in (tmp_path / ".env").read_text(encoding="utf-8")
        assert started == []

    def test_first_run_saves_a_shell_only_key_for_the_service(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The service reads only `.env`, so a provider key exported in this shell is saved there before it starts."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        self._service_manager(monkeypatch)

        result, _paired, started = self._invoke_run(
            config_path,
            "\nopenai\n\n",
            env={"OPENAI_API_KEY": "sk-exported"},
            args=(),
        )

        assert result.exit_code == 0, result.output
        assert "Saved OPENAI_API_KEY from your shell" in normalize_console_output(result.output)
        assert re.findall(r"^OPENAI_API_KEY=.*$", env_path.read_text(encoding="utf-8"), re.MULTILINE) == [
            "OPENAI_API_KEY=sk-exported",
        ]
        assert env_path.stat().st_mode & 0o777 == 0o600
        assert started == []

    @pytest.mark.parametrize("name", ["COPILOT_GITHUB_TOKEN", "COPILOT_GITHUB_TOKEN_FILE"])
    def test_first_run_saves_copilot_auth_for_the_service(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
    ) -> None:
        """Service handoff persists the token or the file reference, never the referenced contents."""
        monkeypatch.setattr("mindroom.cli.setup_detection.detect_single_provider", detect_single_provider)
        config_path = tmp_path / "config.yaml"
        manager = self._service_manager(monkeypatch)
        credential = "test-copilot-token"
        value = credential
        if name.endswith("_FILE"):
            value = "copilot-token"
            (tmp_path / value).write_text(credential, encoding="utf-8")

        raw, _, started = self._invoke_run(config_path, "\n\n", env={name: value}, args=("--provider", "copilot"))
        result = cast("Result", raw)
        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Setup ready" in output
        assert f"Saved {name} from your shell" in output
        assert credential not in output
        env_content = (tmp_path / ".env").read_text(encoding="utf-8")
        assert f"\n{name}={value}\n" in env_content
        if name.endswith("_FILE"):
            assert credential not in env_content
        manager.install_service.assert_called_once()
        assert started == []

    @pytest.mark.parametrize("name", ["COPILOT_GITHUB_TOKEN", "COPILOT_GITHUB_TOKEN_FILE"])
    @pytest.mark.parametrize("value", ["", "   "], ids=["empty", "whitespace"])
    @pytest.mark.parametrize(
        ("env_content", "expected"),
        [
            ("", None),
            ("COPILOT_GITHUB_TOKEN=copilot-dotenv-credential\n", ("copilot-dotenv-credential", None)),
            ("COPILOT_GITHUB_TOKEN_FILE=copilot.token\n", (None, "COPILOT_GITHUB_TOKEN_FILE")),
        ],
        ids=["no-dotenv-token", "valid-dotenv-token", "missing-token-file"],
    )
    def test_service_preserves_copilot_auth_without_overwriting_dotenv(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        value: str,
        env_content: str,
        expected: tuple[str | None, str | None] | None,
    ) -> None:
        """Keep existing Copilot assignments, including a token file reference not yet provisioned."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n", encoding="utf-8")
        env_path = tmp_path / ".env"
        if env_content:
            env_path.write_text(env_content, encoding="utf-8")
        manager = self._service_manager(monkeypatch)

        raw, _, started = self._invoke_run(config_path, "", env={name: value}, args=("--service",))

        result = cast("Result", raw)
        assert result.exit_code == 0, result.output
        manager.install_service.assert_called_once()
        assert started == []
        service_paths = resolve_runtime_paths(config_path=config_path, process_env={})
        if expected is None:
            assert configured_copilot_token(service_paths) == (None, name)
            assert service_paths.env_file_values[name] == value
        else:
            assert configured_copilot_token(service_paths) == expected
            assert env_path.read_text(encoding="utf-8").startswith(env_content)

    @pytest.mark.parametrize(
        "args",
        [
            ("--no-api",),
            ("--api-host", "127.0.0.1"),
            ("--api-port", "9000"),
            ("--storage-path", "chosen-storage"),
            ("--config", "config.yaml"),
        ],
    )
    def test_first_run_does_not_offer_a_service_that_would_run_differently(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        args: tuple[str, ...],
    ) -> None:
        """The service runs a plain `mindroom run`, so a run with other paths or API options is not offered one."""
        config_path = tmp_path / "config.yaml"
        manager = self._service_manager(monkeypatch)
        args = tuple(str(tmp_path / arg) if arg in {"chosen-storage", "config.yaml"} else arg for arg in args)

        result, _paired, started = self._invoke_run(config_path, "\ncodex\n", args=args)

        assert result.exit_code == 0, result.output
        assert "start it at login" not in result.output
        manager.install_service.assert_not_called()
        assert len(started) == 1

    def test_flags_answer_every_first_run_question_without_a_terminal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An agent sets up, pairs, and installs the login service in one command, with the key from its environment."""
        monkeypatch.setattr("mindroom.cli.main.terminal_is_interactive", lambda: False)
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        manager = self._service_manager(monkeypatch)

        result, paired, started = self._invoke_run(
            config_path,
            "",
            env={"OPENAI_API_KEY": "sk-agent"},
            args=("--provider", "openai", "--service"),
        )

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Which model provider should your agents use?" not in output
        assert "[Y/n]" not in output
        assert "provider: openai" in config_path.read_text(encoding="utf-8")
        assert "OPENAI_API_KEY=sk-agent\n" in env_path.read_text(encoding="utf-8")
        assert len(paired) == 1
        assert started == []
        manager.install_service.assert_called_once()

    @pytest.mark.parametrize("preset", ["codex", "openai"])
    def test_provider_flag_sets_up_without_a_terminal_and_runs_here(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        preset: str,
    ) -> None:
        """Without a terminal, `--provider` creates the config with no prompts, and a missing key is skipped."""
        config_path = tmp_path / "config.yaml"
        monkeypatch.setattr("mindroom.cli.main.terminal_is_interactive", lambda: False)
        manager = self._service_manager(monkeypatch)

        result, paired, started = self._invoke_run(config_path, "", args=("--provider", preset))

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Which model provider should your agents use?" not in output
        assert "API key (" not in output
        assert "start it at login" not in output
        assert f"provider: {preset}" in config_path.read_text(encoding="utf-8")
        assert ("Skipped" in output) is (preset == "openai")
        manager.install_service.assert_not_called()
        assert len(paired) == 1
        assert len(started) == 1

    def test_invalid_provider_flag_writes_nothing(self, tmp_path: Path) -> None:
        """An unknown `--provider` fails before setup writes any file."""
        config_path = tmp_path / "config.yaml"

        result, paired, started = self._invoke_run(config_path, "", args=("--provider", "nope"))

        assert result.exit_code == 1
        assert "Invalid --provider value" in normalize_console_output(result.output)
        assert not config_path.exists()
        assert not (tmp_path / ".env").exists()
        assert paired == started == []

    def test_no_service_flag_never_asks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """`--no-service` answers the service question up front, and MindRoom starts in the terminal."""
        config_path = tmp_path / "config.yaml"
        manager = self._service_manager(monkeypatch)

        result, _paired, started = self._invoke_run(config_path, "\ncodex\n", args=("--no-service",))

        assert result.exit_code == 0, result.output
        assert "start it at login" not in result.output
        manager.install_service.assert_not_called()
        assert len(started) == 1

    def test_service_flag_installs_for_an_existing_config_without_asking(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`--service` also works on a rerun after setup, still handing the shell's key to the service."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n", encoding="utf-8")
        manager = self._service_manager(monkeypatch, installed=True)

        result, _paired, started = self._invoke_run(
            config_path,
            "",
            env={"OPENAI_API_KEY": "sk-agent"},
            args=("--service",),
        )

        assert result.exit_code == 0, result.output
        assert "[Y/n]" not in result.output
        assert "OPENAI_API_KEY=sk-agent\n" in (tmp_path / ".env").read_text(encoding="utf-8")
        manager.install_service.assert_called_once()
        assert started == []

    def test_service_flag_fails_before_setup_where_the_service_cannot_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without systemd, `--service` exits before setup or pairing asks a person for anything."""
        config_path = tmp_path / "config.yaml"
        manager = self._service_manager(monkeypatch, available=False)

        result, paired, started = self._invoke_run(config_path, "codex\n", args=("--service",))

        assert result.exit_code == 1
        assert "This machine cannot run a systemd user service." in normalize_console_output(result.output)
        assert not config_path.exists()
        assert paired == started == []
        manager.install_service.assert_not_called()

    @pytest.mark.parametrize(
        "args",
        [
            ("--no-api",),
            ("--api-host", "127.0.0.1"),
            ("--api-port", "9000"),
            ("--storage-path", "elsewhere"),
            ("--config", "elsewhere.yaml"),
        ],
    )
    def test_service_flag_rejects_options_the_service_would_drop(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        args: tuple[str, ...],
    ) -> None:
        """`--service` with options a plain `mindroom run` service would not keep is a usage error before any setup."""
        config_path = tmp_path / "config.yaml"
        manager = self._service_manager(monkeypatch)

        result, paired, started = self._invoke_run(config_path, "codex\n", args=("--service", *args))

        assert result.exit_code == 2
        assert "--service runs a plain `mindroom run`" in normalize_console_output(result.output)
        assert not config_path.exists()
        manager.install_service.assert_not_called()
        assert paired == started == []

    def test_existing_config_does_not_offer_a_login_service(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only first-run setup asks about the service, so every later `mindroom run` starts without a question."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n", encoding="utf-8")
        manager = self._service_manager(monkeypatch)

        result, _paired, started = self._invoke_run(config_path, "", args=())

        assert result.exit_code == 0, result.output
        assert "start it at login" not in result.output
        manager.install_service.assert_not_called()
        assert len(started) == 1

    def test_skipped_key_leaves_placeholder_and_says_where_to_add_it(self, tmp_path: Path) -> None:
        """Pressing Enter writes the `config init` placeholder, which counts as unset, and points to the dashboard and `.env`."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"

        result, paired, started = self._invoke_run(config_path, "\nanthropic\n\n")

        assert result.exit_code == 0, result.output
        assert "ANTHROPIC_API_KEY=your-anthropic-key-here\n" in env_path.read_text(encoding="utf-8")
        output = normalize_console_output(result.output)
        assert "Skipped" in output
        assert "Missing environment variables" not in output
        assert "ANTHROPIC_API_KEY" in output
        assert str(env_path.resolve()) in output
        assert "dashboard" in output
        assert "restart `mindroom run`" in output
        assert len(paired) == 1
        assert len(started) == 1
        assert get_secret_from_env("ANTHROPIC_API_KEY", started[0]) is None

    @pytest.mark.parametrize(
        ("preset", "hint", "needs_restart"),
        [
            ("azure", "Azure OpenAI key and endpoint", True),
            ("bedrock_claude", "AWS Bedrock region", True),
            ("vertexai_claude", "Vertex AI project", True),
            ("codex", "choose Connect Codex", False),
            ("kimi", "/login", False),
            ("ollama", f"ollama pull {OLLAMA_GEMMA}", False),
            ("llama_cpp", "llama.cpp server", False),
        ],
    )
    def test_provider_without_key_shows_setup_hint_instead_of_key_prompt(
        self,
        tmp_path: Path,
        preset: str,
        hint: str,
        needs_restart: bool,
    ) -> None:
        """Providers without one API key skip the prompt, and the hint holds while startup continues."""
        config_path = tmp_path / "config.yaml"

        result, paired, started = self._invoke_run(config_path, f"\n{preset}\n")

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "API key" not in output
        assert hint in output
        assert "before starting" not in output
        assert ("restart `mindroom run`" in output) is needs_restart
        assert len(paired) == 1
        assert len(started) == 1

    def test_key_already_in_environment_is_not_prompted(self, tmp_path: Path) -> None:
        """An exported provider key is used as is; the new `.env` placeholder cannot shadow it."""
        config_path = tmp_path / "config.yaml"

        result, _paired, started = self._invoke_run(config_path, "\nopenai\n", env={"OPENAI_API_KEY": "sk-exported"})

        assert result.exit_code == 0, result.output
        assert "API key (" not in result.output
        assert "OPENAI_API_KEY=your-openai-key-here\n" in (tmp_path / ".env").read_text(encoding="utf-8")
        assert started[0].env_value("OPENAI_API_KEY") == "sk-exported"

    def test_key_is_added_to_env_file_created_by_connect(self, tmp_path: Path) -> None:
        """A `.env` from an earlier `mindroom connect` keeps its values and gains the key and hosted defaults."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("MINDROOM_LOCAL_CLIENT_ID=client\nMINDROOM_LOCAL_CLIENT_SECRET=secret\n", encoding="utf-8")

        result, paired, started = self._invoke_run(config_path, "\nopenrouter\nsk-or-key\n", args=("--no-service",))

        assert result.exit_code == 0, result.output
        env_content = env_path.read_text(encoding="utf-8")
        assert "MINDROOM_LOCAL_CLIENT_ID=client\n" in env_content
        assert "MINDROOM_LOCAL_CLIENT_SECRET=secret\n" in env_content
        assert "OPENROUTER_API_KEY=sk-or-key\n" in env_content
        assert "MATRIX_HOMESERVER=https://mindroom.chat" in env_content
        assert paired == []
        assert started[0].env_value("OPENROUTER_API_KEY") == "sk-or-key"
        # The runtime this setup starts serves the dashboard on every interface by default.
        dashboard_key = started[0].env_value("MINDROOM_API_KEY")
        assert dashboard_key
        assert f"MINDROOM_API_KEY={dashboard_key}\n" in env_content

    @pytest.mark.parametrize(
        ("args", "process_env"),
        [((), {"MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true"}), (("--api-host", "127.0.0.1"), {})],
        ids=["explicit-open", "loopback"],
    )
    def test_first_run_does_not_generate_an_unneeded_dashboard_key(
        self,
        tmp_path: Path,
        args: tuple[str, ...],
        process_env: dict[str, str],
    ) -> None:
        """Creating a starter config does not bypass the run command's dashboard key policy."""
        config_path = tmp_path / "config.yaml"

        result, _, started = self._invoke_run(config_path, "\nopenai\nsk-typed\n", args=args, env=process_env)

        assert result.exit_code == 0, result.output
        assert started[0].env_value("MINDROOM_API_KEY") is None
        assert "MINDROOM_API_KEY" not in started[0].env_file_values

    def test_existing_config_starts_without_prompts(self, tmp_path: Path) -> None:
        """An existing config goes straight to startup even in a terminal."""
        config_path = tmp_path / "config.yaml"
        original = "agents: {}\nmodels: {}\nrouter:\n  model: default\n"
        config_path.write_text(original, encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "")

        assert result.exit_code == 0, result.output
        assert "Which model provider should your agents use?" not in result.output
        assert "Welcome to MindRoom" not in result.output
        assert config_path.read_text(encoding="utf-8") == original
        assert len(started) == 1

    def test_storage_path_option_seeds_the_selected_storage(self, tmp_path: Path) -> None:
        """`run --storage-path` puts the Mind workspace and `.env` storage root under the chosen directory."""
        config_path = tmp_path / "config.yaml"
        storage = tmp_path / "chosen-storage"

        result, _paired, started = self._invoke_run(
            config_path,
            "\ncodex\n",
            args=("--no-api", "--storage-path", str(storage)),
        )

        assert result.exit_code == 0, result.output
        env_content = (tmp_path / ".env").read_text(encoding="utf-8")
        assert f"MINDROOM_STORAGE_PATH={storage.resolve()}\n" in env_content
        assert agent_workspace_root_path(storage.resolve(), "mind").is_dir()
        assert not (tmp_path / "mindroom_data").exists()
        assert started[0].storage_root == storage.resolve()

    def test_env_write_failure_leaves_no_config_behind(self, tmp_path: Path) -> None:
        """A `.env` that cannot be written fails setup before `config.yaml` exists, so the next run asks again."""
        config_path = tmp_path / "config.yaml"
        real_env = tmp_path / "elsewhere.env"
        real_env.write_text("", encoding="utf-8")
        (tmp_path / ".env").symlink_to(real_env)

        result, paired, started = self._invoke_run(config_path, "\nopenai\nsk-typed\n")

        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "Refusing to write env file through a symlink" in normalize_console_output(result.output)
        assert "sk-typed" not in result.output
        assert not config_path.exists()
        assert real_env.read_text(encoding="utf-8") == ""
        assert paired == []
        assert started == []

    def test_template_placeholder_key_is_prompted_and_replaced(self, tmp_path: Path) -> None:
        """A leftover `.env` placeholder is not a key: first-run asks and replaces it."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=your-openai-key-here\n", encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "\nopenai\nsk-real\n")

        assert result.exit_code == 0, result.output
        assert "OpenAI API key" in result.output
        env_content = env_path.read_text(encoding="utf-8")
        assert "OPENAI_API_KEY=sk-real\n" in env_content
        assert "your-openai-key-here" not in env_content
        assert started[0].env_value("OPENAI_API_KEY") == "sk-real"

    @pytest.mark.parametrize("exported", ["", "your-openai-key-here"])
    def test_typed_key_wins_over_exported_empty_or_placeholder_value(self, tmp_path: Path, exported: str) -> None:
        """An exported value that counts as unset cannot shadow the key typed at the prompt for this run."""
        config_path = tmp_path / "config.yaml"

        result, _paired, started = self._invoke_run(
            config_path,
            "\nopenai\nsk-typed\n",
            env={"OPENAI_API_KEY": exported},
        )

        assert result.exit_code == 0, result.output
        assert "OpenAI API key" in result.output
        assert "OPENAI_API_KEY=sk-typed\n" in (tmp_path / ".env").read_text(encoding="utf-8")
        assert get_secret_from_env("OPENAI_API_KEY", started[0]) == "sk-typed"

    def test_skipped_key_leaves_template_placeholder_unset(self, tmp_path: Path) -> None:
        """A skipped key leaves a leftover placeholder in `.env`, and it still never counts as a configured key."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=your-openai-key-here # replace this\n", encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "\nopenai\n\n")

        assert result.exit_code == 0, result.output
        assert "OpenAI API key" in result.output
        assert "Skipped" in result.output
        assert "OPENAI_API_KEY=your-openai-key-here # replace this\n" in env_path.read_text(encoding="utf-8")
        # The placeholder supplies no key, so the dashboard still offers to connect the provider.
        config = load_config_yaml(config_path)
        assert missing_model_api_key_provider(config, started[0], "default") == "openai"

    def test_typed_key_replaces_every_existing_assignment(self, tmp_path: Path) -> None:
        """Duplicate assignments in an existing `.env` cannot override the typed key, since dotenv reads the last one."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=\nOPENAI_API_KEY=your-openai-key-here\n", encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "\nopenai\nsk-typed\n")

        assert result.exit_code == 0, result.output
        assert re.findall(r"^OPENAI_API_KEY=.*$", env_path.read_text(encoding="utf-8"), re.MULTILINE) == [
            "OPENAI_API_KEY=sk-typed",
        ]
        assert started[0].env_value("OPENAI_API_KEY") == "sk-typed"

    def test_real_env_file_key_is_used_without_prompt(self, tmp_path: Path) -> None:
        """A real key already in `.env` is used without a prompt and left unchanged."""
        config_path = tmp_path / "config.yaml"
        env_path = tmp_path / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-real\n", encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "\nopenai\n")

        assert result.exit_code == 0, result.output
        assert "Using OPENAI_API_KEY from your environment." in result.output
        assert "OPENAI_API_KEY=sk-real\n" in env_path.read_text(encoding="utf-8")
        assert started[0].env_value("OPENAI_API_KEY") == "sk-real"

    def test_template_placeholder_key_is_reported_missing_at_startup(self, tmp_path: Path) -> None:
        """An unedited `config init` placeholder counts as a missing key in the startup check."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "agents: {}\nmodels:\n  default:\n    provider: openai\n    id: gpt-6-astra\nrouter:\n  model: default\n",
            encoding="utf-8",
        )
        (tmp_path / ".env").write_text("OPENAI_API_KEY=your-openai-key-here\n", encoding="utf-8")

        result, _paired, started = self._invoke_run(config_path, "")

        assert result.exit_code == 0, result.output
        assert "openai: Set OPENAI_API_KEY" in normalize_console_output(result.output)
        assert len(started) == 1


# ---------------------------------------------------------------------------
# run command error handling
# ---------------------------------------------------------------------------


class TestRunErrorHandling:
    """Tests for friendly error messages in `mindroom run`."""

    def test_run_missing_config(self, tmp_path: Path) -> None:
        """Run suggests config setup commands when config is missing."""
        cfg = tmp_path / "no_such_config.yaml"
        mock_main = AsyncMock()

        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run"], cfg)

        assert result.exit_code == 1
        assert "No config found" in result.output
        assert "mindroom config init" in result.output
        assert (
            "In an interactive terminal: create a hosted starter config, pair, and start"
            in normalize_console_output(
                result.output,
            )
        )
        provider_guidance = (
            "mindroom config init --provider "
            "{anthropic,azure,bedrock_claude,claude_code,codex,github_copilot,kimi,llama.cpp,ollama,openai,openrouter,"
            "vertexai_claude}"
        )
        assert provider_guidance in result.output
        assert "mindroom run --provider" in result.output
        assert "Without a terminal" in normalize_console_output(result.output)
        mock_main.assert_not_awaited()
        assert not cfg.exists()

    def test_load_active_config_or_exit_uses_runtime_process_env_for_missing_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Top-level missing-config output should respect the explicit runtime snapshot."""
        missing = tmp_path / "runtime-missing.yaml"
        ambient = tmp_path / "ambient-missing.yaml"
        runtime_paths = constants_module.resolve_primary_runtime_paths(config_path=missing, process_env={})
        monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(ambient))

        with pytest.raises(typer.Exit):
            _load_active_config_or_exit(runtime_paths)

        output = normalize_console_output(capsys.readouterr().out)
        assert str(missing.resolve()) in output
        assert str(ambient.resolve()) not in output

    def test_run_invalid_config(self, tmp_path: Path) -> None:
        """Run shows friendly error when config is invalid."""
        bad_cfg = tmp_path / "config.yaml"
        bad_cfg.write_text("agents: not_a_dict\n")
        result = _invoke_with_runtime(["run"], bad_cfg)
        assert result.exit_code == 1
        assert "Invalid configuration" in result.output

    def test_run_invalid_plugin_manifest_name(self, tmp_path: Path) -> None:
        """Run should let startup continue when a plugin manifest is malformed."""
        plugin_root = tmp_path / "plugins" / "bad-name"
        plugin_root.mkdir(parents=True)
        (plugin_root / "mindroom.plugin.json").write_text(
            json.dumps({"name": "BadName", "tools_module": None, "skills": []}),
            encoding="utf-8",
        )
        bad_cfg = tmp_path / "config.yaml"
        bad_cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n"
            "plugins:\n  - ./plugins/bad-name\n",
        )
        mock_main = AsyncMock()

        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run"], bad_cfg)

        assert result.exit_code == 0
        mock_main.assert_awaited_once()
        assert "Invalid configuration" not in result.output

    def test_run_tolerates_missing_plugin_path(self, tmp_path: Path) -> None:
        """Run should let the orchestrator start when an optional plugin path is missing."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
            "router:\n  model: default\n"
            "plugins:\n  - ./plugins/this-plugin-does-not-exist\n",
            encoding="utf-8",
        )
        mock_main = AsyncMock()

        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run"], cfg)

        assert result.exit_code == 0
        mock_main.assert_awaited_once()
        assert "Invalid configuration" not in result.output

    def test_run_invalid_utf8_config(self, tmp_path: Path) -> None:
        """Run should report unreadable config text without a traceback."""
        bad_cfg = tmp_path / "config.yaml"
        bad_cfg.write_bytes(b"\xff\xfe\x00\x00")

        result = _invoke_with_runtime(["run"], bad_cfg)

        assert result.exit_code == 1
        assert "Invalid configuration" in result.output
        assert "Could not read configuration text" in result.output

    def test_run_explains_a_refused_connection_and_reraises_other_os_errors(self, tmp_path: Path) -> None:
        """A connection-looking OS error gets the homeserver checklist; any other one is not hidden behind it."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=OSError("Connection refused"))):
            refused = _invoke_with_runtime(["run"], cfg, env={"MATRIX_HOMESERVER": "https://matrix.example.test"})
        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=ConnectionResetError("peer hung up"))):
            reset = _invoke_with_runtime(["run"], cfg)
        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=OSError("No space left on device"))):
            other = _invoke_with_runtime(["run"], cfg)

        for explained in (refused, reset):
            assert explained.exit_code == 1
            assert isinstance(explained.exception, SystemExit)
            assert "Could not connect to the Matrix homeserver" in explained.output
        assert "MATRIX_HOMESERVER is set correctly (current: https://matrix.example.test)" in refused.output
        assert isinstance(other.exception, OSError)
        assert "Could not connect to the Matrix homeserver" not in other.output

    @pytest.mark.parametrize(
        "error",
        [
            PermanentStartupError("GOOGLE_APPLICATION_CREDENTIALS is invalid"),
            MatrixSessionPoisonedError("MindRoom stopped because code's Matrix durable sync session was poisoned"),
        ],
        ids=["permanent-startup", "poisoned-session"],
    )
    def test_run_reports_failure_without_traceback(
        self,
        tmp_path: Path,
        error: PermanentStartupError | MatrixSessionPoisonedError,
    ) -> None:
        """Friendly runtime failures exit nonzero with an explanation rather than an implementation traceback."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=error)):
            result = _invoke_with_runtime(["run"], cfg)

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert f"Error: {error}" in normalize_console_output(result.output)
        assert "Traceback" not in result.output

    def test_run_refuses_dashboard_auth_settings_it_cannot_serve(self, tmp_path: Path) -> None:
        """Dashboard auth settings MindRoom cannot serve stop startup with their message, before anything runs."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        mock_main = AsyncMock()

        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run"], cfg, env={"MINDROOM_DASHBOARD_URL": "https://admin.example.org"})

        assert result.exit_code == 1
        assert "Error: MINDROOM_DASHBOARD_URL requires trusted upstream auth" in result.output
        assert isinstance(result.exception, SystemExit)
        mock_main.assert_not_called()

    def test_avatars_generate_reports_avatar_generation_failure(
        self,
        tmp_path: Path,
    ) -> None:
        """Avatar generation should exit cleanly when generation fails."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)

        with patch(
            "mindroom.avatar_generation.run_avatar_generation",
            AsyncMock(side_effect=AvatarGenerationError("Avatar generation failed. See errors above.")),
        ):
            result = _invoke_with_runtime(["avatars", "generate"], cfg)

        assert result.exit_code == 1
        assert "Avatar generation failed" in normalize_console_output(result.output)


# ---------------------------------------------------------------------------
# version & help
# ---------------------------------------------------------------------------


class TestVersionAndHelp:
    """Tests for version and help commands."""

    def test_version_command(self) -> None:
        """Version command prints the version string."""
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "MindRoom version" in result.output

    def test_help_mentions_config(self) -> None:
        """Top-level help includes key subcommands."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "config" in result.output
        assert "avatars" in result.output
        assert "threads" in result.output

    def test_threads_export_help_shows_export_flags(self) -> None:
        """Thread export help should expose the one-shot and watch controls."""
        result = runner.invoke(app, ["threads", "export", "--help"])
        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "--watch" in output
        assert "--interval" in output
        assert "--room" in output
        assert "--output" in output

    def test_threads_export_runs_once_and_forwards_options(self, tmp_path: Path) -> None:
        """Thread export command should invoke the exporter with CLI options."""
        config_path = tmp_path / "config.yaml"
        storage_path = tmp_path / "storage"
        output_path = tmp_path / "exports"
        _write_minimal_runtime_config(config_path)

        with patch(
            "mindroom.cli.thread_export.request_thread_export",
            new=AsyncMock(return_value=ThreadExportStats(output_dir=output_path)),
        ) as export_threads_once:
            result = _invoke_with_runtime(
                [
                    "threads",
                    "export",
                    "--output",
                    str(output_path),
                    "--room",
                    "lob",
                    "--interval",
                    "7",
                    "--max-thread-roots",
                    "11",
                ],
                config_path,
                storage_path=storage_path,
            )

        assert result.exit_code == 0
        export_threads_once.assert_awaited_once()
        export_kwargs = export_threads_once.await_args.kwargs
        assert export_kwargs["output_dir"] == output_path
        assert export_kwargs["room_filter"] == "lob"
        assert export_kwargs["max_thread_roots"] == 11
        assert export_kwargs["include_invited_rooms"] is True
        assert export_kwargs["runtime_paths"].storage_root == storage_path.resolve()

    def test_threads_export_formats_target_and_thread_failures(self, tmp_path: Path) -> None:
        """Thread export output should render target failures without fake room placeholders."""
        config_path = tmp_path / "config.yaml"
        output_path = tmp_path / "exports"
        _write_minimal_runtime_config(config_path)
        room = ThreadExportRoom(
            key="lobby",
            room_id="!lobby:localhost",
            alias="#lobby:localhost",
            name="Lobby",
        )
        stats = ThreadExportStats(
            output_dir=output_path,
            failed_items=(
                failure_for_target("overlapping output directory"),
                failure_for_room(
                    room,
                    "history fetch failed",
                    thread_id="$thread:localhost",
                ),
            ),
        )

        with patch(
            "mindroom.cli.thread_export.request_thread_export",
            new=AsyncMock(return_value=stats),
        ):
            result = _invoke_with_runtime(
                ["threads", "export", "--output", str(output_path)],
                config_path,
            )

        output = normalize_console_output(result.output)
        assert result.exit_code == 1
        assert "Failed target: overlapping output directory" in output
        assert "Failed: lobby $thread:localhost: history fetch failed" in output
        assert "None" not in output

    def test_threads_export_prints_an_export_failure_without_matrix_hints(self, tmp_path: Path) -> None:
        """Export talks to the MindRoom API, so even a connection-looking failure is shown as it is."""
        config_path = tmp_path / "config.yaml"

        with patch(
            "mindroom.cli.thread_export.request_thread_export",
            new=AsyncMock(side_effect=OSError("Connection refused")),
        ):
            result = _invoke_with_runtime(["threads", "export"], config_path)

        output = normalize_console_output(result.output)
        assert result.exit_code == 1
        assert "Error: Connection refused" in output
        assert "Matrix" not in output

    def test_threads_export_forwards_no_invited_rooms_flag(self, tmp_path: Path) -> None:
        """The --no-invited-rooms flag should reach the exporter."""
        config_path = tmp_path / "config.yaml"
        storage_path = tmp_path / "storage"
        _write_minimal_runtime_config(config_path)

        with patch(
            "mindroom.cli.thread_export.request_thread_export",
            new=AsyncMock(return_value=ThreadExportStats(output_dir=tmp_path / "exports")),
        ) as export_threads_once:
            result = _invoke_with_runtime(
                ["threads", "export", "--no-invited-rooms"],
                config_path,
                storage_path=storage_path,
            )

        assert result.exit_code == 0
        assert export_threads_once.await_args.kwargs["include_invited_rooms"] is False

    @pytest.mark.asyncio
    async def test_threads_export_watch_retries_runtime_errors(self, tmp_path: Path) -> None:
        """Watch mode should keep running after a transient exporter error."""
        config_path = tmp_path / "config.yaml"
        storage_path = tmp_path / "storage"
        output_path = tmp_path / "exports"
        _write_minimal_runtime_config(config_path)
        sleep_count = 0

        async def sleep_once_then_stop(seconds: int) -> None:
            nonlocal sleep_count
            assert seconds == 7
            sleep_count += 1
            if sleep_count == 2:
                raise typer.Exit(0)

        export_results = [
            RuntimeError("temporary"),
            ThreadExportStats(output_dir=output_path),
        ]
        with (
            patch(
                "mindroom.cli.thread_export.request_thread_export",
                new=AsyncMock(side_effect=export_results),
            ) as export_once,
            patch("mindroom.cli.main.asyncio.sleep", new=sleep_once_then_stop),
            pytest.raises(typer.Exit) as exit_info,
        ):
            await _threads_export(
                config_path=config_path,
                storage_path=storage_path,
                output=output_path,
                room=None,
                watch=True,
                interval=7,
                max_thread_roots=11,
                include_invited_rooms=True,
            )

        assert exit_info.value.exit_code == 0
        assert export_once.await_count == 2
        assert sleep_count == 2


# ---------------------------------------------------------------------------
# run command: API server flags
# ---------------------------------------------------------------------------


class TestRunApiFlags:
    """Tests for --api/--no-api, --api-port, --api-host flags."""

    @pytest.fixture(autouse=True)
    def _clear_dashboard_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in (
            "SUPABASE_URL",
            "SUPABASE_ANON_KEY",
            "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED",
            "MINDROOM_WORKER_BACKEND",
            "MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD",
        ):
            monkeypatch.delenv(name, raising=False)

    def test_run_help_shows_api_flags(self) -> None:
        """Run --help lists the new API server flags."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "--config" in output
        assert "-c" in output
        assert "--api" in output
        assert "--no-api" in output
        assert "--api-port" in output
        assert "--api-host" in output

    def test_run_passes_api_defaults(self, tmp_path: Path) -> None:
        """Run passes api=True, port=8765, host=0.0.0.0 by default."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        mock_main = AsyncMock()
        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run"], cfg)
        assert result.exit_code == 0
        mock_main.assert_awaited_once()
        kwargs = mock_main.call_args
        assert kwargs.kwargs["api"] is True
        assert kwargs.kwargs["api_port"] == 8765
        assert kwargs.kwargs["api_host"] == "0.0.0.0"  # noqa: S104

    @pytest.mark.parametrize("args", [(), ("--api-host", "192.0.2.10"), ("--api-host", "::")])
    @pytest.mark.parametrize("original", [None, "# keep me\nMINDROOM_PORT=8765\n", "MINDROOM_API_KEY\n"])
    @pytest.mark.parametrize(
        "process_env",
        [{}, {"MINDROOM_API_KEY": ""}],
        ids=["unset", "exported-blank"],
    )
    def test_run_generates_dashboard_key_for_non_loopback(
        self,
        tmp_path: Path,
        args: tuple[str, ...],
        original: str | None,
        process_env: dict[str, str],
    ) -> None:
        """An unconfigured non-loopback dashboard gets a persistent, private key before starting."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        env_path = tmp_path / ".env"
        if original is not None:
            env_path.write_text(original, encoding="utf-8")
            env_path.chmod(0o644)

        with patch("mindroom.orchestrator.main", AsyncMock()) as bot_main:
            result = _invoke_with_runtime(["run", *args], cfg, env=process_env)

        assert result.exit_code == 0, result.output
        runtime_paths = bot_main.await_args.kwargs["runtime_paths"]
        key = runtime_paths.env_value("MINDROOM_API_KEY")
        assert key
        assert len(key) >= 43
        assert key not in result.output
        assert f"Generated MINDROOM_API_KEY in {env_path.resolve()}" in result.output
        content = env_path.read_text(encoding="utf-8")
        assert f"MINDROOM_API_KEY={key}\n" in content
        assert content.startswith(original or "")
        assert stat.S_IMODE(env_path.stat().st_mode) == 0o600

    @pytest.mark.parametrize(
        ("args", "env", "env_text", "warning_address"),
        [
            ((), {"MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true"}, None, "0.0.0.0:8765"),
            (("--api-host", "::"), {}, "MINDROOM_API_KEY=\n", "[::]:8765"),
            ((), {"MINDROOM_API_KEY": "dashboard-key"}, None, None),
            (
                (),
                {"MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true", "MINDROOM_API_KEY": "dashboard-key"},
                None,
                None,
            ),
            ((), {}, "MINDROOM_API_KEY=dashboard-key\n", None),
            (
                (),
                {
                    "MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true",
                    "SUPABASE_URL": "https://supabase.example.test",
                    "SUPABASE_ANON_KEY": "anon-key",
                },
                None,
                None,
            ),
            (
                (),
                {"MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true", "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED": "true"},
                None,
                None,
            ),
            (("--api-host", "127.0.0.1"), {}, None, None),
            (("--api-host", "::1"), {}, None, None),
            (("--api-host", "localhost"), {}, None, None),
            (("--api-host", "LOCALHOST."), {}, None, None),
            (("--no-api",), {}, None, None),
        ],
    )
    def test_run_preserves_existing_credentials_and_open_access_choices(
        self,
        tmp_path: Path,
        args: tuple[str, ...],
        env: dict[str, str],
        env_text: str | None,
        warning_address: str | None,
    ) -> None:
        """Only a missing key on an otherwise unprotected exposed bind needs to be written."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        env_path = tmp_path / ".env"
        if env_text is not None:
            env_path.write_text(env_text, encoding="utf-8")

        with patch("mindroom.orchestrator.main", AsyncMock()) as bot_main:
            result = _invoke_with_runtime(["run", *args], cfg, env=env)

        assert result.exit_code == 0, result.output
        assert (env_path.read_text(encoding="utf-8") if env_path.exists() else None) == env_text
        runtime_paths = bot_main.await_args.kwargs["runtime_paths"]
        assert runtime_paths.env_value("MINDROOM_API_KEY") == (
            env.get("MINDROOM_API_KEY") or (env_text or "").removeprefix("MINDROOM_API_KEY=").strip() or None
        )
        output = normalize_console_output(result.output)
        assert ("without MINDROOM_API_KEY" in output) is (warning_address is not None)
        if warning_address is not None:
            assert f"listens on {warning_address} without" in output
            assert str(env_path.resolve()) in output

    def test_run_still_generates_dashboard_key_for_dedicated_workers_with_helm_opt_out(self, tmp_path: Path) -> None:
        """The explicit setting only bypasses the new non-loopback rule, not worker protection."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        process_env = {"MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD": "true", "MINDROOM_WORKER_BACKEND": "docker"}

        with patch("mindroom.orchestrator.main", AsyncMock()) as bot_main:
            result = _invoke_with_runtime(["run"], cfg, env=process_env)

        assert result.exit_code == 0, result.output
        assert bot_main.await_args.kwargs["runtime_paths"].env_value("MINDROOM_API_KEY")
        assert "Generated MINDROOM_API_KEY" in result.output

    @pytest.mark.parametrize(
        ("args", "api_enabled"),
        [(("--no-api",), False), (("--api-host", "127.0.0.1"), True), ((), None)],
        ids=["no-api", "loopback", "non-loopback"],
    )
    def test_run_with_unresolved_dashboard_key_and_dedicated_workers(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        args: tuple[str, ...],
        api_enabled: bool | None,
    ) -> None:
        """An unresolved secret warns for worker-only checks but blocks non-loopback startup."""
        monkeypatch.delenv("MISSING", raising=False)
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        env_path = cfg.with_name(".env")
        env_text = "MINDROOM_API_KEY=${MISSING}\n"
        env_path.write_text(env_text, encoding="utf-8")

        with patch("mindroom.orchestrator.main", AsyncMock()) as bot_main:
            result = _invoke_with_runtime(["run", *args], cfg, env={"MINDROOM_WORKER_BACKEND": "docker"})

        output = normalize_console_output(result.output)
        assert "resolves to an empty key" in output
        assert env_path.read_text(encoding="utf-8") == env_text
        if api_enabled is None:
            assert result.exit_code == 1, result.output
            assert "set 'MINDROOM_API_KEY=' in .env to explicitly opt out" in output
            bot_main.assert_not_called()
        else:
            assert result.exit_code == 0, result.output
            assert "Warning: Dedicated workers can reach the dashboard API without MINDROOM_API_KEY" in output
            bot_main.assert_awaited_once()
            assert bot_main.await_args.kwargs["api"] is api_enabled

    @pytest.mark.parametrize("error", [PermissionError("denied"), OSError("read-only filesystem")])
    def test_run_refuses_non_loopback_when_dashboard_key_cannot_be_written(
        self,
        narrow_markup_dir: Path,
        error: OSError,
    ) -> None:
        """If the .env write fails, tell the operator how to proceed and do not start the server."""
        cfg = narrow_markup_dir / "config.yaml"
        _write_minimal_runtime_config(cfg)

        with (
            patch.object(config_cli, "write_private_env_text", side_effect=error),
            patch("mindroom.orchestrator.main", AsyncMock()) as bot_main,
        ):
            result = _invoke_with_runtime(["run"], cfg)

        assert result.exit_code == 1, result.output
        assert f"could not write MINDROOM_API_KEY to {cfg.with_name('.env').resolve()} ({error})" in result.output
        assert "Make .env and its directory writable for a standalone config" in result.output
        assert (
            "bind with --api-host 127.0.0.1, or set 'MINDROOM_API_KEY=' in .env to explicitly opt out" in result.output
        )
        bot_main.assert_not_called()

    def test_run_does_not_replace_read_only_dotenv_in_writable_directory(self, tmp_path: Path) -> None:
        """Directory writability must not allow the automatic key to replace a read-only .env."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        env_path = tmp_path / ".env"
        env_path.write_text("# leave alone\n", encoding="utf-8")
        env_path.chmod(0o444)

        with patch("mindroom.orchestrator.main", AsyncMock()) as bot_main:
            result = _invoke_with_runtime(["run"], cfg)

        assert result.exit_code == 1, result.output
        assert "Existing env file is not writable" in result.output
        assert env_path.read_text(encoding="utf-8") == "# leave alone\n"
        assert stat.S_IMODE(env_path.stat().st_mode) == 0o444
        bot_main.assert_not_called()

    def test_run_no_api_flag(self, tmp_path: Path) -> None:
        """Run --no-api passes api=False to bot main."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        mock_main = AsyncMock()
        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run", "--no-api"], cfg)
        assert result.exit_code == 0
        assert mock_main.call_args.kwargs["api"] is False

    @pytest.mark.parametrize(("operator_port", "port"), [(None, "9000"), ("8800", "8800")])
    def test_run_custom_port_and_host(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        operator_port: str | None,
        port: str,
    ) -> None:
        """Run --api-port and --api-host reach bot main, and the port is MINDROOM_PORT unless the operator set one.

        The default OpenID audience, OAuth callbacks, and the server Chat finds then name the port the API serves on.
        """
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        if operator_port is None:
            monkeypatch.delenv("MINDROOM_PORT", raising=False)
        else:
            monkeypatch.setenv("MINDROOM_PORT", operator_port)
        mock_main = AsyncMock()
        with patch("mindroom.orchestrator.main", mock_main):
            result = _invoke_with_runtime(["run", "--api-port", "9000", "--api-host", "127.0.0.1"], cfg)
        assert result.exit_code == 0
        assert mock_main.call_args.kwargs["api_port"] == 9000
        assert mock_main.call_args.kwargs["api_host"] == "127.0.0.1"
        assert mock_main.call_args.kwargs["runtime_paths"].env_value("MINDROOM_PORT") == port

    def test_run_config_path_updates_runtime_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Run should let an explicit config path own the implicit storage root."""
        ambient_config = tmp_path / "ambient" / "config.yaml"
        ambient_config.parent.mkdir()
        ambient_config.write_text("agents: {}\nmodels: {}\n", encoding="utf-8")
        config_dir = tmp_path / "selected"
        cfg = config_dir / "config.yaml"
        config_dir.mkdir()
        _write_minimal_runtime_config(cfg)
        monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(ambient_config))
        monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)

        async def _fake_main(**kwargs: object) -> None:
            runtime_paths = kwargs["runtime_paths"]
            assert isinstance(runtime_paths, constants_module.RuntimePaths)
            assert runtime_paths.config_path == cfg.resolve()
            assert runtime_paths.storage_root == config_dir.resolve() / "mindroom_data"
            assert runtime_paths.process_env["MINDROOM_CONFIG_PATH"] == str(cfg.resolve())
            assert runtime_paths.process_env["MINDROOM_STORAGE_PATH"] == str(
                config_dir.resolve() / "mindroom_data",
            )

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=_fake_main)) as mock_main:
            result = runner.invoke(app, ["run", "--config", str(cfg)])

        assert result.exit_code == 0
        mock_main.assert_awaited_once()

    def test_run_config_short_flag_updates_runtime_paths(
        self,
        tmp_path: Path,
    ) -> None:
        """Run should expose `-c` as the short form for explicit config selection."""
        config_dir = tmp_path / "selected"
        cfg = config_dir / "config.yaml"
        config_dir.mkdir()
        _write_minimal_runtime_config(cfg)

        async def _fake_main(**kwargs: object) -> None:
            runtime_paths = kwargs["runtime_paths"]
            assert isinstance(runtime_paths, constants_module.RuntimePaths)
            assert runtime_paths.config_path == cfg.resolve()
            assert runtime_paths.storage_root == config_dir.resolve() / "mindroom_data"

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=_fake_main)) as mock_main:
            result = runner.invoke(app, ["run", "-c", str(cfg)])

        assert result.exit_code == 0
        mock_main.assert_awaited_once()

    def test_run_storage_path_updates_runtime_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Run should thread `--storage-path` through the explicit runtime context."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        runtime_storage = tmp_path / "runtime-storage"
        monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)

        async def _fake_main(**kwargs: object) -> None:
            runtime_paths = kwargs["runtime_paths"]
            assert isinstance(runtime_paths, constants_module.RuntimePaths)
            assert runtime_paths.storage_root == runtime_storage.resolve()
            assert runtime_paths.storage_root == runtime_storage.resolve()
            assert constants_module.tracking_dir(runtime_paths) == runtime_storage.resolve() / "tracking"
            assert constants_module.matrix_state_file(runtime_paths) == runtime_storage.resolve() / "matrix_state.yaml"
            save_matrix_state(MatrixState(), runtime_paths)
            assert (runtime_storage.resolve() / "matrix_state.yaml").exists()

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=_fake_main)) as mock_main:
            result = _invoke_with_runtime(["run", "--storage-path", str(runtime_storage)], cfg)

        assert result.exit_code == 0
        mock_main.assert_awaited_once()

    def test_run_short_config_path_keeps_storage_path_override(self, tmp_path: Path) -> None:
        """Run should allow `-c` with an explicit storage override."""
        config_dir = tmp_path / "profile"
        config_dir.mkdir()
        cfg = config_dir / "config.yaml"
        _write_minimal_runtime_config(cfg)
        storage_root = tmp_path / "explicit-storage"

        async def _fake_main(**kwargs: object) -> None:
            runtime_paths = kwargs["runtime_paths"]
            assert isinstance(runtime_paths, constants_module.RuntimePaths)
            assert runtime_paths.config_path == cfg.resolve()
            assert runtime_paths.storage_root == storage_root.resolve()

        with patch("mindroom.orchestrator.main", AsyncMock(side_effect=_fake_main)) as mock_main:
            result = runner.invoke(app, ["run", "-c", str(cfg), "--storage-path", str(storage_root)])

        assert result.exit_code == 0
        mock_main.assert_awaited_once()


class TestAvatarsCommands:
    """Tests for `mindroom avatars`."""

    def test_avatars_help_lists_subcommands(self) -> None:
        """The avatars command should expose generate and sync subcommands."""
        result = runner.invoke(app, ["avatars", "--help"])
        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "generate" in output
        assert "sync" in output

    def test_avatars_generate_runs_generation(self, tmp_path: Path) -> None:
        """Avatar generation command should invoke the generation workflow."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        run_avatar_generation = AsyncMock()
        with patch("mindroom.avatar_generation.run_avatar_generation", run_avatar_generation):
            result = _invoke_with_runtime(["avatars", "generate"], cfg)
        assert result.exit_code == 0
        run_avatar_generation.assert_awaited_once()
        assert run_avatar_generation.await_args.args[0].config_path == cfg.resolve()

    def test_avatars_generate_force_passes_force_true(self, tmp_path: Path) -> None:
        """Avatar generation command should expose an explicit force flag."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        run_avatar_generation = AsyncMock()

        with patch("mindroom.avatar_generation.run_avatar_generation", run_avatar_generation):
            result = _invoke_with_runtime(["avatars", "generate", "--force"], cfg)

        assert result.exit_code == 0
        run_avatar_generation.assert_awaited_once()
        assert run_avatar_generation.await_args.kwargs["force"] is True

    def test_avatars_sync_runs_matrix_sync(self, tmp_path: Path) -> None:
        """Avatar sync command should invoke the Matrix sync workflow."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        set_room_avatars_in_matrix = AsyncMock()

        with patch("mindroom.avatar_generation.set_room_avatars_in_matrix", set_room_avatars_in_matrix):
            result = _invoke_with_runtime(["avatars", "sync"], cfg)

        assert result.exit_code == 0
        set_room_avatars_in_matrix.assert_awaited_once()
        assert set_room_avatars_in_matrix.await_args.args[0].config_path == cfg.resolve()

    def test_avatars_sync_force_passes_force_true(self, tmp_path: Path) -> None:
        """Avatar sync command should expose an explicit force flag."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        set_room_avatars_in_matrix = AsyncMock()

        with patch("mindroom.avatar_generation.set_room_avatars_in_matrix", set_room_avatars_in_matrix):
            result = _invoke_with_runtime(["avatars", "sync", "--force"], cfg)

        assert result.exit_code == 0
        set_room_avatars_in_matrix.assert_awaited_once()
        assert set_room_avatars_in_matrix.await_args.kwargs["force"] is True

    def test_avatars_sync_reports_sync_failure(self, tmp_path: Path) -> None:
        """Unexpected avatar sync failures should propagate for debugging."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        with patch(
            "mindroom.avatar_generation.set_room_avatars_in_matrix",
            AsyncMock(side_effect=RuntimeError("boom")),
        ):
            result = _invoke_with_runtime(["avatars", "sync"], cfg)

        assert result.exit_code == 1
        assert isinstance(result.exception, RuntimeError)
        assert str(result.exception) == "boom"

    def test_avatars_sync_requires_initialized_router_account(
        self,
        tmp_path: Path,
    ) -> None:
        """Avatar sync should fail when the router account has not been initialized yet."""
        cfg = tmp_path / "config.yaml"
        _write_minimal_runtime_config(cfg)
        with patch(
            "mindroom.avatar_generation.set_room_avatars_in_matrix",
            AsyncMock(side_effect=AvatarSyncError("No router account found in Matrix state.")),
        ):
            result = _invoke_with_runtime(["avatars", "sync"], cfg)

        assert result.exit_code == 1
        assert "No router account found in Matrix state." in normalize_console_output(result.output)


# ---------------------------------------------------------------------------
# mindroom doctor
# ---------------------------------------------------------------------------

_VALID_CONFIG = (
    "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
    "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
    "router:\n  model: default\n"
)
_VALID_VERTEXAI_CLAUDE_CONFIG = (
    "models:\n  default:\n    provider: vertexai_claude\n    id: claude-sonnet-5\n"
    "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
    "router:\n  model: default\n"
)
_VALID_MULTI_VERTEXAI_CLAUDE_CONFIG = (
    "models:\n"
    "  default:\n    provider: vertexai_claude\n    id: claude-sonnet-5\n"
    "  fast:\n    provider: vertexai_claude\n    id: claude-haiku-4-5\n"
    "agents:\n  assistant:\n    display_name: Assistant\n    model: default\n"
    "router:\n  model: default\n"
)


def _save_dashboard_model_key(cfg: Path, storage: Path, model_name: str) -> None:
    """Save a model's own key the way the dashboard Models editor does."""
    runtime_paths = constants_module.resolve_runtime_paths(config_path=cfg, storage_path=storage.resolve())
    get_runtime_shared_credentials_manager(runtime_paths).save_credentials(
        f"model:{model_name}",
        {"api_key": "sk-dashboard"},
    )


def _record_doctor_requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, str]]]:
    """Make every doctor HTTP probe succeed and record its URL and headers."""
    requests: list[tuple[str, dict[str, str]]] = []
    monkeypatch.setattr(
        "mindroom.cli.doctor.constants.runtime_matrix_homeserver",
        lambda *_args, **_kwargs: "http://localhost:8008",
    )
    response = httpx.Response(200, json={"versions": ["v1.1"]})
    monkeypatch.setattr(
        "mindroom.cli.doctor.httpx.get",
        lambda url, headers=None, **_kw: requests.append((str(url), headers or {})) or response,
    )
    return requests


def _vertex_ok(_request: httpx2.Request) -> httpx.Response:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": "OK"}],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }
    return streamed_reply(message)


def _vertex_wire(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx2.Request], httpx.Response],
) -> list[httpx2.Request]:
    """Answer the model requests doctor sends through the shared model HTTP client, recording each one."""
    requests: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx.Response:
        requests.append(request)
        return respond(request)

    client = httpx2.AsyncClient(transport=httpx2_transport(record))
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", client.send)
    return requests


def _ambient_google_credentials(monkeypatch: pytest.MonkeyPatch, failure: Exception | None = None) -> None:
    """Stand in for the host's Application Default Credentials, so no check reaches Google."""

    def default(*_args: object, **_kwargs: object) -> tuple[GoogleCredentials, str]:
        if failure is not None:
            raise failure
        return GoogleCredentials(token="ambient-token"), "ambient-project"  # noqa: S106 - synthetic credential

    monkeypatch.setattr("google.auth.default", default)


def _patch_homeserver_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch httpx.get to simulate a reachable homeserver."""
    _record_doctor_requests(monkeypatch)


def _patch_homeserver_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch httpx.get to simulate an unreachable homeserver."""
    monkeypatch.setattr(
        "mindroom.cli.doctor.constants.runtime_matrix_homeserver",
        lambda *_args, **_kwargs: "http://localhost:8008",
    )

    def _raise(*_a: object, **_kw: object) -> None:
        msg = "Connection refused"
        raise httpx.ConnectError(msg)

    monkeypatch.setattr("mindroom.cli.doctor.httpx.get", _raise)


class TestDoctor:
    """Tests for `mindroom doctor`."""

    @pytest.fixture(autouse=True)
    def _no_exported_anthropic_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Clear an Anthropic endpoint, token, or key exported in the shell; an endpoint makes doctor skip the key check."""
        for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(name, raising=False)

    @pytest.fixture(autouse=True)
    def _healthy_embedder_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep the real-embedding probe off the network; specific tests override it."""
        monkeypatch.setattr("mindroom.cli.doctor.probe_embedder", lambda *_args: None)

    @pytest.fixture(autouse=True)
    def _reachable_ollama(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Answer every Ollama server check, such as the default memory LLM's, as a running server would."""
        monkeypatch.setattr("mindroom.cli.doctor._ollama_reachable", lambda _options: (True, ""))

    def test_all_checks_pass(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports all green when everything is fine."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # for default memory embedder
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "✓" in result.output
        assert "✗" not in result.output
        assert "8 passed" in result.output
        assert "0 failed" in result.output
        assert "1 warning" in result.output  # memory LLM not configured
        assert "Providers:" in result.output
        assert "anthropic (1 model)" in result.output
        assert "anthropic: ANTHROPIC_API_KEY valid" in result.output

    def test_warns_when_encryption_store_missing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor warns when a bot's persisted device has no encryption store; the internal user never has one."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        runtime_paths = constants_module.resolve_runtime_paths(config_path=cfg, storage_path=storage)
        save_matrix_state(
            MatrixState(
                accounts={
                    "agent_general": MatrixAccount(
                        username="mindroom_general",
                        password="pw",  # noqa: S106
                        domain="localhost",
                        device_id="LOSTDEVICE",
                    ),
                    "agent_user": MatrixAccount(
                        username="mindroom_user",
                        password="pw",  # noqa: S106
                        domain="localhost",
                        device_id="HTTPONLY",
                    ),
                },
            ),
            runtime_paths,
        )

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        assert "Encryption store missing for agent_general" in result.output
        assert "does not start until" in result.output
        assert "agent_user" not in result.output
        assert "3 warnings" in result.output  # memory, unstamped existing storage, and encryption store

    def test_doctor_reports_disabled_memory_backend(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor should distinguish disabled memory from file-backed memory."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"{_VALID_CONFIG}memory: none\n")
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        assert "Memory backend: disabled" in result.output
        assert "Memory backend: file" not in result.output

    def test_doctor_uses_active_config_sibling_env_from_exported_config_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor should honor active-config sibling env keys without pre-activating runtime globals."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        (tmp_path / ".env").write_text(
            "ANTHROPIC_API_KEY=sk-test\nOPENAI_API_KEY=sk-test\n",
            encoding="utf-8",
        )
        _patch_homeserver_ok(monkeypatch)

        result = runner.invoke(app, ["doctor"], env={"MINDROOM_CONFIG_PATH": str(cfg)})

        assert result.exit_code == 0
        assert "Set ANTHROPIC_API_KEY" not in result.output
        assert "OPENAI_API_KEY" not in result.output

    def test_uses_status_for_steps(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor wraps checks in status contexts for interactive progress feedback."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        status_messages: list[str] = []

        class _DummyStatus:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_args: object) -> bool:
                return False

        def _status(message: str, **_kwargs: object) -> _DummyStatus:
            status_messages.append(message)
            return _DummyStatus()

        monkeypatch.setattr("mindroom.cli.doctor.console.status", _status)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert len(status_messages) == 9
        assert "Checking storage format" in status_messages[0]
        assert any("Matrix homeserver" in msg for msg in status_messages)
        assert any("pairing" in msg for msg in status_messages)
        assert any("memory config" in msg for msg in status_messages)
        assert any("encryption stores" in msg for msg in status_messages)

    def test_missing_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports failure when config file is missing."""
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], tmp_path / "missing.yaml", storage_path=tmp_path / "storage")
        assert result.exit_code == 1
        assert "Config file not found" in result.output

    def test_invalid_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports failure when config is invalid YAML/schema."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: not_a_dict\n")
        storage = tmp_path / "storage"
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 1
        assert "Config invalid" in result.output

    def test_invalid_utf8_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports unreadable config text as a config failure."""
        cfg = tmp_path / "config.yaml"
        cfg.write_bytes(b"\xff\xfe\x00\x00")
        storage = tmp_path / "storage"
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 1
        assert "Config invalid" in result.output
        assert "Could not read configuration text" in result.output

    def test_missing_api_key_is_warning(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor warns (not fails) on missing API keys."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "anthropic: Set ANTHROPIC_API_KEY (models: default)" in result.output
        assert "2 warnings" in result.output

    def test_an_automation_no_plugin_provides_fails_the_config_check(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor rejects a config that `config validate` rejects, and still checks the providers it names."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG + "defaults:\n  automations:\n    - {name: missing_check, cron: '0 * * * *'}\n")
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        output = normalize_console_output(result.output)
        assert result.exit_code == 1, output
        assert "✗ Config invalid: defaults.automations: 'missing_check' is not provided by any loaded plugin" in output
        assert "anthropic: ANTHROPIC_API_KEY valid" in output
        assert "1 failed" in output

    @pytest.mark.parametrize("key_source", ["config", "dashboard"])
    def test_model_with_own_api_key_does_not_need_provider_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        key_source: str,
    ) -> None:
        """Doctor does not warn about a shared key that every model of the provider replaces."""
        cfg = tmp_path / "config.yaml"
        storage = tmp_path / "storage"
        if key_source == "config":
            cfg.write_text(
                _VALID_CONFIG.replace("id: claude-sonnet-5\n", "id: claude-sonnet-5\n    api_key: sk-config\n"),
            )
        else:
            cfg.write_text(_VALID_CONFIG)
            _save_dashboard_model_key(cfg, storage, "default")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "ANTHROPIC_API_KEY" not in result.output

    @pytest.mark.parametrize("key_source", ["config", "dashboard", "unreadable-store"])
    def test_shared_key_is_never_sent_to_endpoint_of_model_with_own_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        key_source: str,
    ) -> None:
        """Doctor sends the shared key only to endpoints of models that use it, and to the default one when unsure."""
        cfg = tmp_path / "config.yaml"
        storage = tmp_path / "storage"
        cfg.write_text(
            "models:\n  default:\n    provider: openai\n    id: m\n"
            "  together:\n    provider: openai\n    id: m\n"
            + ("    api_key: tg-own\n" if key_source == "config" else "")
            + "    extra_kwargs:\n      base_url: https://api.together.xyz/v1\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n",
        )
        if key_source == "dashboard":
            _save_dashboard_model_key(cfg, storage, "together")
        if key_source == "unreadable-store":

            def _unreadable_store(*_args: object) -> None:
                msg = "credential store unreadable"
                raise OSError(msg)

            monkeypatch.setattr(
                "mindroom.providers.credentials.get_runtime_shared_credentials_manager",
                _unreadable_store,
            )
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        requests = _record_doctor_requests(monkeypatch)

        _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        shared_key_urls = [url for url, headers in requests if headers.get("Authorization") == "Bearer sk-shared"]
        assert shared_key_urls == ["https://api.openai.com/v1/models"]

    @pytest.mark.parametrize("allowed_uses_shared_key", [False, True])
    @pytest.mark.parametrize("blocked_proxy", [False, True])
    def test_ai_policy_requires_a_permitted_consumer_at_the_shared_key_probe_endpoint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        allowed_uses_shared_key: bool,
        blocked_proxy: bool,
    ) -> None:
        """A permitted model on localhost with its own key cannot authorize a public OpenAI probe."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: openai\n    id: m\n    tags: [allowed]\n"
            + (
                ""
                if allowed_uses_shared_key
                else "    api_key: sk-local\n    extra_kwargs:\n      base_url: http://localhost:9292/v1\n"
            )
            + "  blocked:\n    provider: openai\n    id: m\n"
            + ("    extra_kwargs:\n      base_url: https://proxy.example/v1\n" if blocked_proxy else "")
            + "router:\n  model: default\nmemory: none\nai_policy:\n  default: [allowed]\n",
        )
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL_FILE", raising=False)
        requests = _record_doctor_requests(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=tmp_path / "storage")

        assert result.exit_code == 0, result.output
        shared_key_urls = [url for url, headers in requests if headers.get("Authorization") == "Bearer sk-shared"]
        assert shared_key_urls == (["https://api.openai.com/v1/models"] if allowed_uses_shared_key else [])
        note = "Skipped due to AI policy: openai: no permitted destination"
        assert (note in normalize_console_output(result.output)) == (not allowed_uses_shared_key)

    def test_homeserver_unreachable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports failure when Matrix homeserver is unreachable."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_fail(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 1
        assert "Matrix homeserver unreachable" in result.output

    def test_storage_not_writable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports failure when storage directory is not writable."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=Path("/proc/fake_mindroom_storage"))
        assert result.exit_code == 1
        assert "Storage not writable" in result.output

    def test_doctor_prints_config_and_storage_paths_whole_on_one_line(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The config folder, config file, storage, and a credential-store error print as written, each on one line."""
        cfg = narrow_markup_dir / "config.yaml"
        storage = narrow_markup_dir / "storage"
        text = str(narrow_markup_dir)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        missing = _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()
        cfg.mkdir()
        directory = _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()
        cfg.rmdir()
        cfg.write_text(_VALID_CONFIG)
        (narrow_markup_dir / "a-file").write_text("")
        unwritable_storage = narrow_markup_dir / "a-file" / "storage"
        with patch(
            "mindroom.cli.doctor.get_runtime_credentials_manager",
            side_effect=OSError(f"Cannot open {text}"),
        ) as credentials:
            unwritable = _invoke_with_runtime(["doctor"], cfg, storage_path=unwritable_storage).output.splitlines()
            credentials.assert_not_called()
            credential_error = _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()

        assert f"Config directory: {narrow_markup_dir}" in missing
        assert f"✗ Config file not found: {cfg}" in missing
        assert f"✓ Storage writable: {storage}/" in missing
        assert f"✗ Config path is not a file: {cfg}" in directory
        assert f"✓ Config file: {cfg}" in unwritable
        assert f"! Could not open the credential store (Cannot open {text})" in credential_error
        assert any(line.startswith("✗ MindRoom cannot start with this storage:") for line in unwritable)
        assert any(
            line.startswith(f"storage at {unwritable_storage} failed storage format validation:") for line in unwritable
        )

    def test_doctor_prints_the_homeserver_whole_on_one_line(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Each homeserver result prints a homeserver Rich would read as markup, and its error, whole on one line."""
        cfg = narrow_markup_dir / "config.yaml"
        storage = narrow_markup_dir / "storage"
        text = str(narrow_markup_dir)
        homeserver = f"http://localhost:8008{text}"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setattr(
            "mindroom.cli.doctor.constants.runtime_matrix_homeserver",
            lambda *_args, **_kwargs: homeserver,
        )

        def doctor(response: httpx.Response | httpx.HTTPError, config: str = _VALID_CONFIG) -> list[str]:
            def get(*_args: object, **_kwargs: object) -> httpx.Response:
                if isinstance(response, httpx.HTTPError):
                    raise response
                return response

            cfg.write_text(config)
            monkeypatch.setattr("mindroom.cli.doctor.httpx.get", get)
            return _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()

        versions = httpx.Response(200, json={"versions": ["v1.1"]})
        reachable = doctor(versions)
        unreachable = doctor(httpx.ConnectError(f"Cannot connect to {text}"))
        failing = doctor(httpx.Response(502))
        without_sliding_sync = doctor(versions, f"{_VALID_CONFIG}matrix_sync:\n  mode: sliding\n")

        assert f"✓ Matrix homeserver: {homeserver}" in reachable
        assert f"✗ Matrix homeserver unreachable: {homeserver} (Cannot connect to {text})" in unreachable
        assert f"✗ Matrix homeserver HTTP 502: {homeserver}" in failing
        assert (
            f"✗ Matrix homeserver does not advertise MSC4186 Simplified Sliding Sync ({MSC4186_UNSTABLE_FEATURE}): "
            f"{homeserver}. Set matrix_sync.mode: classic or upgrade the homeserver."
        ) in without_sliding_sync

    def test_doctor_prints_config_issues_whole_on_one_line(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A config error and an automation issue that name long, markup-like keys print whole on one line."""
        cfg = narrow_markup_dir / "config.yaml"
        storage = narrow_markup_dir / "storage"
        model = "[/x]-" + "a-model-name-long-enough-to-pass-eighty-columns-" * 2
        agent = "an_agent_name_long_enough_to_push_the_config_issue_past_eighty_columns"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        cfg.write_text(
            _VALID_CONFIG.replace("agents:\n", f'  "{model}":\n    provider: anthropic\n    id: c\nagents:\n'),
        )
        rejected = _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()
        cfg.write_text(
            _VALID_CONFIG.replace("  assistant:\n", f"  {agent}:\n").replace(
                "    model: default\n",
                "    model: default\n    automations:\n      - {name: weekly_digest, cron: '0 9 * * 1'}\n",
            ),
        )
        unprovided = _invoke_with_runtime(["doctor"], cfg, storage_path=storage).output.splitlines()

        assert any(
            line.startswith("✗ Config invalid: ") and f"rename models.{model} and update every reference" in line
            for line in rejected
        ), rejected
        assert (
            f"✗ Config invalid: agents.{agent}.automations: 'weekly_digest' is not provided by any loaded plugin"
        ) in unprovided

    def test_doctor_prints_a_pairing_error_and_a_missing_store_whole_on_one_line(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A pairing error naming a markup-like path, and a missing store of a long-named bot, print on one line."""
        cfg = narrow_markup_dir / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = narrow_markup_dir / "storage"
        text = str(narrow_markup_dir)
        account = "agent_" + "a_long_agent_name_" * 5
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        monkeypatch.setattr(
            "mindroom.cli.doctor.local_pairing_required",
            Mock(side_effect=ValueError(f"Unreadable credentials in {text}")),
        )
        save_matrix_state(
            MatrixState(
                accounts={
                    account: MatrixAccount(
                        username="mindroom_general",
                        password="pw",  # noqa: S106
                        domain="localhost",
                        device_id="LOSTDEVICE",
                    ),
                },
            ),
            constants_module.resolve_runtime_paths(config_path=cfg, storage_path=storage),
        )

        lines = _invoke_with_runtime(
            ["doctor"],
            cfg,
            storage_path=storage,
            env={"MINDROOM_PROVISIONING_URL": "https://mindroom.chat"},
        ).output.splitlines()

        assert f"✗ Pairing: Unreadable credentials in {text}" in lines
        assert (
            f"⚠ Encryption store missing for {account} (@mindroom_general:localhost, device LOSTDEVICE); "
            "that bot does not start until its store is restored from a backup"
        ) in lines

    def test_skips_config_checks_when_missing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor skips config-validation and provider checks when config is missing."""
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], tmp_path / "missing.yaml", storage_path=tmp_path / "storage")
        assert "Config valid" not in result.output
        assert "Providers:" not in result.output
        assert "API key" not in result.output

    def test_invalid_api_key_is_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor reports failure when an API key is rejected by the provider."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invalid")
        monkeypatch.setattr(
            "mindroom.cli.doctor.constants.runtime_matrix_homeserver",
            lambda *_args, **_kwargs: "http://localhost:8008",
        )

        def _mock_get(url: str, **_kw: object) -> httpx.Response:
            if "/_matrix/" in str(url):
                return httpx.Response(200, json={"versions": ["v1.1"]})
            return httpx.Response(401, json={"error": "invalid"})

        monkeypatch.setattr("mindroom.cli.doctor.httpx.get", _mock_get)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 1
        assert "anthropic: ANTHROPIC_API_KEY invalid (HTTP 401)" in result.output

    def test_provider_summary_multiple_providers(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor shows provider summary with correct model counts."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n"
            "  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "  fast:\n    provider: anthropic\n    id: claude-haiku-4-5\n"
            "  gpt:\n    provider: openai\n    id: gpt-5.6-terra\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "anthropic (2 models)" in result.output
        assert "openai (1 model)" in result.output

    def test_vertexai_claude_connection_check_passes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates Vertex AI Claude with one tiny Messages request through the runtime's Claude adapter."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        _ambient_google_credentials(monkeypatch)
        requests = _vertex_wire(monkeypatch, _vertex_ok)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        assert "vertexai_claude connection valid for claude-sonnet-5" in result.output
        [request] = requests
        assert request.url.path == (
            "/v1/projects/mindroom-test/locations/us-central1/publishers/anthropic/models/claude-sonnet-5:streamRawPredict"
        )
        assert request.headers["authorization"] == "Bearer ambient-token"
        assert request.extensions["timeout"]["read"] == 10
        body = json.loads(request.content)
        assert (body["max_tokens"], body["messages"]) == (
            1,
            [{"role": "user", "content": [{"type": "text", "text": "Reply with OK."}]}],
        )

    @pytest.mark.parametrize(
        "extra_kwargs",
        [
            {"client_params": {"project_id": "own-project", "region": "us-east5"}},
            {"project_id": "own-project", "client_params": {"region": "us-east5"}},
        ],
        ids=["client-params", "mixed-levels"],
    )
    def test_vertexai_claude_connection_check_uses_the_model_s_own_project_and_region(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extra_kwargs: dict[str, object],
    ) -> None:
        """A model that sets its project and region, at either level of its settings, is checked where it sends."""
        _ambient_google_credentials(monkeypatch)
        requests = _vertex_wire(monkeypatch, _vertex_ok)
        runtime_paths = constants_module.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        )
        model = ModelConfig(provider="vertexai_claude", id="claude-sonnet-5", extra_kwargs=extra_kwargs)

        assert _validate_vertexai_claude_connection(model, runtime_paths) == (True, "")
        assert [request.url.path for request in requests] == [
            "/v1/projects/own-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-5:streamRawPredict",
        ]

    def test_vertexai_claude_connection_uses_runtime_adc_credentials(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor should authenticate with the credentials the runtime env names."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        (tmp_path / ".env").write_text("GOOGLE_APPLICATION_CREDENTIALS=adc.json\n", encoding="utf-8")
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        loaded: list[str] = []

        def _load_adc(path: str) -> GoogleCredentials:
            loaded.append(path)
            return GoogleCredentials(token="file-token")  # noqa: S106 - synthetic credential

        monkeypatch.setattr("mindroom.providers.google_adc.load_google_application_credentials", _load_adc)
        requests = _vertex_wire(monkeypatch, _vertex_ok)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        assert loaded == [str((tmp_path / "adc.json").resolve())]
        assert [request.headers["authorization"] for request in requests] == ["Bearer file-token"]

    def test_vertexai_claude_connection_checks_each_configured_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates every configured Vertex AI Claude model by its actual ID."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_MULTI_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        _ambient_google_credentials(monkeypatch)
        requests = _vertex_wire(monkeypatch, _vertex_ok)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        assert "vertexai_claude connection valid for claude-sonnet-5" in result.output
        assert "vertexai_claude connection valid for claude-haiku-4-5" in result.output
        assert [request.url.path.rsplit("/", 1)[-1] for request in requests] == [
            "claude-sonnet-5:streamRawPredict",
            "claude-haiku-4-5:streamRawPredict",
        ]

    def test_vertexai_claude_missing_env_is_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor warns when Vertex AI Claude is configured without required env vars."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID_FILE", raising=False)
        monkeypatch.delenv("CLOUD_ML_REGION", raising=False)
        monkeypatch.delenv("CLOUD_ML_REGION_FILE", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "vertexai_claude: could not validate connection" in result.output
        assert "ANTHROPIC_VERTEX_PROJECT_ID" in result.output
        assert "CLOUD_ML_REGION" in result.output

    def test_vertexai_claude_missing_adc_is_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor warns when Vertex AI Claude cannot find Google credentials."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        _ambient_google_credentials(monkeypatch, DefaultCredentialsError("ADC unavailable"))
        requests = _vertex_wire(monkeypatch, _vertex_ok)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "vertexai_claude: could not validate connection" in output
        assert "ADC unavailable" in output
        assert requests == []

    def test_vertexai_claude_missing_adc_file_is_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor fails when an explicit Vertex AI ADC file path is invalid."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing-adc.json"))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 1
        output = normalize_console_output(result.output)
        assert "vertexai_claude connection failed for claude-sonnet-5" in output
        assert "GOOGLE_APPLICATION_CREDENTIALS points to a file that does not exist" in output

    def test_vertexai_claude_invalid_adc_file_is_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor fails when an explicit Vertex AI ADC file cannot be loaded."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        adc_path = tmp_path / "invalid-adc.json"
        adc_path.write_text('{"type":"authorized_user"}\n', encoding="utf-8")
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == 1
        output = normalize_console_output(result.output)
        assert "vertexai_claude connection failed for claude-sonnet-5" in output
        assert "Failed to load GOOGLE_APPLICATION_CREDENTIALS" in output

    @pytest.mark.parametrize(
        ("failure", "exit_code", "message"),
        [
            ("rejected", 1, "HTTP 403"),
            ("offline", 0, "could not validate connection"),
        ],
    )
    def test_vertexai_claude_api_failures(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure: str,
        exit_code: int,
        message: str,
    ) -> None:
        """A rejected request fails the check; an unreachable endpoint only leaves it unverified."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_VALID_VERTEXAI_CLAUDE_CONFIG)
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mindroom-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "us-central1")
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        _ambient_google_credentials(monkeypatch)

        def respond(request: httpx2.Request) -> httpx.Response:
            if failure == "offline":
                message = "unreachable"
                raise httpx2.ConnectError(message, request=request)
            error = {"type": "error", "error": {"type": "permission_error", "message": "denied"}}
            return httpx.Response(403, json=error)

        _vertex_wire(monkeypatch, respond)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)

        assert result.exit_code == exit_code
        assert message in normalize_console_output(result.output)

    def test_custom_base_url_is_not_sent_the_shared_key(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A model with a custom base_url gets no shared-key check, at that endpoint or at the provider's API."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n"
            "  default:\n"
            "    provider: openai\n"
            "    id: local-model\n"
            "    extra_kwargs:\n"
            "      base_url: http://localhost:9292/v1\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
        monkeypatch.setattr(
            "mindroom.cli.doctor.constants.runtime_matrix_homeserver",
            lambda *_args, **_kwargs: "http://localhost:8008",
        )

        called_urls: list[str] = []

        def _mock_get(url: str, **_kw: object) -> httpx.Response:
            called_urls.append(str(url))
            if "/_matrix/client/versions" in str(url):
                return httpx.Response(200, json={"versions": ["v1.1"]})
            return httpx.Response(200, json={})

        monkeypatch.setattr("mindroom.cli.doctor.httpx.get", _mock_get)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        output = " ".join(result.output.split())
        assert (
            "OPENAI_API_KEY not checked: models.default.extra_kwargs.base_url may send it elsewhere or send another key in its place"
            in output
        )
        assert not any("localhost:9292" in u or "api.openai.com" in u for u in called_urls)

    def test_memory_ollama_embedder_checks_reachability(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor checks ollama embedder reachability via /api/tags."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  embedder:\n"
            "    provider: ollama\n"
            "    config:\n"
            "      model: nomic-embed-text\n"
            "      host: http://localhost:11434\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "Memory embedder: ollama reachable" in result.output

    def test_memory_configured_llm_validates_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates configured memory LLM API key."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  llm:\n"
            "    provider: openai\n"
            "    config:\n"
            "      model: gpt-5.6-luna\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "Memory LLM (openai/gpt-5.6-luna): OPENAI_API_KEY valid" in result.output
        assert "Memory embedder:" in result.output

    def test_memory_llm_missing_key_is_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor warns when memory LLM API key is not set."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  llm:\n"
            "    provider: openai\n"
            "    config:\n"
            "      model: gpt-5.6-luna\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        _patch_homeserver_ok(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "Memory LLM (openai/gpt-5.6-luna): OPENAI_API_KEY not set" in result.output

    def test_memory_llm_explicit_key_is_validated_without_env_key(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates the explicit memory LLM key Mem0 uses instead of asking for the shared one."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            _VALID_CONFIG
            + "memory:\n  llm:\n    provider: openai\n    config:\n      model: m\n      api_key: sk-mem\n",
        )
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        requests = _record_doctor_requests(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=tmp_path / "storage")
        assert "OPENAI_API_KEY not set" not in result.output
        assert "Memory LLM (openai/m): memory.llm.config.api_key valid" in result.output
        assert ("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-mem"}) in requests

    def test_memory_llm_host_keeps_the_shared_key_from_every_server(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A memory LLM ``host`` counts as an endpoint setting, so the shared key is not checked, though Mem0 drops it."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            _VALID_CONFIG
            + "memory:\n  llm:\n    provider: openai\n    config:\n      model: m\n      host: https://gateway.example/v1\n",
        )
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        requests = _record_doctor_requests(monkeypatch)

        _invoke_with_runtime(["doctor"], cfg, storage_path=tmp_path / "storage")

        shared_key_urls = [url for url, headers in requests if headers.get("Authorization") == "Bearer sk-shared"]
        assert shared_key_urls == []

    def test_memory_llm_explicit_key_at_an_openai_base_url_is_not_checked(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An ``openai_base_url`` skips the memory LLM key check, even for ``memory.llm.config.api_key``."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            _VALID_CONFIG + "memory:\n  llm:\n    provider: openai\n    config:\n      model: gpt-oss-low\n"
            "      openai_base_url: http://localllm:9292/v1\n      api_key: sk-mem\n",
        )
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-shared")
        requests = _record_doctor_requests(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=tmp_path / "storage")
        output = " ".join(result.output.split())
        assert "memory.llm.config.api_key not checked: memory.llm.config.openai_base_url may send it" in output
        assert not any(headers.get("Authorization") == "Bearer sk-mem" for _url, headers in requests)

    @pytest.mark.parametrize("policy_enabled", [False, True])
    def test_memory_gemini_vertexai_skips_public_key_probe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        policy_enabled: bool,
    ) -> None:
        """Vertex mode uses ADC, even with an explicit Gemini API key and permission to use the LLM."""
        llm = {"provider": "gemini", "tags": ["allowed"], "config": {"vertexai": True, "api_key": "sk-test"}}
        policy = {"default": ["allowed"]} if policy_enabled else None
        config = Config.model_validate({"ai_policy": policy, "memory": {"llm": llm}})
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
        requests = _record_doctor_requests(monkeypatch)

        counts = _check_memory_llm(config, runtime_paths)

        assert requests == []
        assert counts == (0, 0, 1)

    def test_ai_policy_skips_unbound_memory_key_checks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Permitted Mem0 tags do not authorize guessed probes with unrelated shared credentials."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            _VALID_CONFIG + "ai_policy:\n  default: [allowed]\n"
            "memory:\n  backend: mem0\n"
            "  llm:\n    provider: groq\n    tags: [allowed]\n    config: {model: m}\n"
            "  embedder:\n    provider: gemini\n    tags: [allowed]\n    config: {model: m}\n",
        )
        (tmp_path / ".env").write_text("GROQ_API_KEY=groq-test\nGOOGLE_API_KEY=google-test\n")
        requests = _record_doctor_requests(monkeypatch)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=tmp_path / "storage")

        assert result.exit_code == 0, result.output
        assert requests == [("http://localhost:8008/_matrix/client/versions", {})]
        output = normalize_console_output(result.output)
        assert "Skipped due to AI policy: Memory LLM (groq/m): no permitted destination" in output
        assert "Skipped due to AI policy: Memory embedder (gemini): no permitted destination" in output

    def test_memory_openai_embedder_host_runs_embeddings_smoke_test(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates custom OpenAI embedder hosts with one probe round-trip."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  embedder:\n"
            "    provider: openai\n"
            "    config:\n"
            "      model: embeddinggemma:300m\n"
            "      host: http://llama.local/v1\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        probed_hosts: list[str | None] = []

        def _mock_probe(config: Config, _runtime_paths: object) -> None:
            probed_hosts.append(config.memory.embedder.config.host)

        monkeypatch.setattr("mindroom.cli.doctor.probe_embedder", _mock_probe)

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "embedding round-trip succeeded" in result.output
        assert probed_hosts == ["http://llama.local/v1"]

    def test_memory_openai_embedder_local_host_error_has_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor adds a local-network hint for .local routing failures."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  embedder:\n"
            "    provider: openai\n"
            "    config:\n"
            "      model: embeddinggemma:300m\n"
            "      host: http://llama.local/v1\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)
        monkeypatch.setattr(
            "mindroom.cli.doctor.probe_embedder",
            lambda *_args: "embedder endpoint unreachable",
        )

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        output = normalize_console_output(result.output)
        assert "could not reach embeddings" in output
        assert "endpoint (http://llama.local/v1)" in output
        assert "reachable LAN" in output
        assert "instead of .local" in output

    def test_memory_sentence_transformers_embedder_runs_local_smoke_test(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Doctor validates sentence-transformers embedders by loading the local model."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models:\n  default:\n    provider: anthropic\n    id: claude-sonnet-5\n"
            "agents:\n  a:\n    display_name: A\n    model: default\n"
            "router:\n  model: default\n"
            "memory:\n"
            "  embedder:\n"
            "    provider: sentence_transformers\n"
            "    config:\n"
            "      model: sentence-transformers/all-MiniLM-L6-v2\n",
        )
        storage = tmp_path / "storage"
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        _patch_homeserver_ok(monkeypatch)

        class _FakeEmbedder:
            def embed(self, texts: list[str], *, purpose: str) -> list[list[float]]:
                assert texts == ["mindroom doctor embedder check"]
                assert purpose == "query"
                return [[0.1, 0.2, 0.3]]

        monkeypatch.setattr(
            "mindroom.cli.doctor.create_sentence_transformers_embedder",
            lambda _runtime_paths, _model: _FakeEmbedder(),
        )

        result = _invoke_with_runtime(["doctor"], cfg, storage_path=storage)
        assert result.exit_code == 0
        assert "sentence_transformers/sentence-transformers/all-MiniLM-L6-v2" in result.output
        assert "local model loaded" in result.output


# ---------------------------------------------------------------------------
# mindroom connect
# ---------------------------------------------------------------------------


# A config whose only owner placeholder is in administrators, which pairing replaces.
_OWNER_PLACEHOLDER_CONFIG = (
    f"models: {{}}\nagents: {{}}\nrouter:\n  model: default\nadministrators:\n  - {OWNER_MATRIX_USER_ID_PLACEHOLDER}\n"
)


class TestConnect:
    """Tests for `mindroom connect` pairing command."""

    @pytest.mark.parametrize(("outcome", "expected_exit"), [("success", 0), ("failure", 1)])
    def test_graceful_cancel_preserves_result_during_process_shutdown(
        self,
        tmp_path: Path,
        outcome: str,
        expected_exit: int,
    ) -> None:
        """A real SIGTERM after the command returns must not replace its saved result."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\n")
        script = """\
import atexit
import os
import signal
import sys
import mindroom.cli.connect as cli_connect
from mindroom.cli.main import app

def pair(*args, **kwargs):
    print("pair-result", flush=True)
    if sys.argv[2] == "failure":
        raise ValueError("test save failure; recovery exports")

cli_connect.pair_local_install = pair
atexit.register(lambda: os.kill(os.getpid(), signal.SIGTERM))
app(["connect", "--path", sys.argv[1], "--force", "--graceful-cancel",
     "--provisioning-url", "https://provisioning.example"])
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(cfg), outcome],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert "pair-result" in result.stdout, result.stderr
        assert result.returncode == expected_exit, result.stdout + result.stderr
        assert ("recovery exports" in result.stdout) == (outcome == "failure")

    @pytest.mark.parametrize("cancel_at", ["waiting", "claiming", "saving", "config", "save_error"])
    def test_graceful_cancel_stops_waiting_but_finishes_claimed_credentials(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        cancel_at: str,
    ) -> None:
        """A cancellation before a claim saves nothing; one during a claim or save preserves its outcome."""
        cfg = tmp_path / "config.yaml"
        config_text = f"agents: {{}}\nowner: {OWNER_MATRIX_USER_ID_PLACEHOLDER}\n"
        cfg.write_text(config_text)
        env = tmp_path / ".env"
        env.write_text("EXISTING=value\n")
        handlers: list[Callable[[int, object], None] | signal.Handlers] = [signal.SIG_DFL]

        def install_handler(
            signum: int,
            handler: Callable[[int, object], None] | signal.Handlers,
        ) -> Callable[[int, object], None] | signal.Handlers:
            assert signum == signal.SIGTERM
            previous = handlers[-1]
            handlers.append(handler)
            return previous

        def cancel() -> None:
            handler = handlers[-1]
            assert callable(handler)
            handler(signal.SIGTERM, None)

        responses = self._device_flow_responses()

        def post(_url: str, **_kwargs: object) -> httpx.Response:
            if len(responses) == 1 and cancel_at == "claiming":
                cancel()
            return responses.pop(0)

        persist = cli_connect._persist_local_provisioning_env
        replace = cli_connect._replace_owner_placeholders_in_config

        def save(**_kwargs: object) -> object:
            if cancel_at in {"saving", "save_error"}:
                cancel()
            if cancel_at == "save_error":
                msg = "test write failure"
                raise OSError(msg)
            return DEFAULT

        def replace_owner(**_kwargs: object) -> object:
            if cancel_at == "config":
                cancel()
            return DEFAULT

        monkeypatch.setattr(signal, "signal", install_handler)
        monkeypatch.setattr(cli_connect, "_httpx_post", post)
        monkeypatch.setattr(time, "sleep", lambda _seconds: cancel() if cancel_at == "waiting" else None)
        monkeypatch.setattr(cli_connect, "_persist_local_provisioning_env", Mock(wraps=persist, side_effect=save))
        monkeypatch.setattr(
            cli_connect,
            "_replace_owner_placeholders_in_config",
            Mock(wraps=replace, side_effect=replace_owner),
        )
        result = _invoke_with_runtime(
            ["connect", "--graceful-cancel", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )
        assert handlers[-1] == signal.SIG_IGN

        expected_exit = {"waiting": 130, "save_error": 1}.get(cancel_at, 0)
        assert result.exit_code == expected_exit, result.output
        saved = expected_exit == 0
        assert "EXISTING=value" in env.read_text()
        assert ("MINDROOM_LOCAL_CLIENT_SECRET=secret-123" in env.read_text()) == saved
        assert yaml.safe_load(cfg.read_text()) == {
            "agents": {},
            "owner": "@alice:mindroom.chat" if saved else OWNER_MATRIX_USER_ID_PLACEHOLDER,
        }
        assert saved or cfg.read_text() == config_text
        assert saved or env.read_text() == "EXISTING=value\n"
        assert ("MINDROOM_LOCAL_CLIENT_SECRET=secret-123" in result.output) == (cancel_at == "save_error")
        assert len(responses) == (1 if cancel_at == "waiting" else 0)

    @staticmethod
    def _device_flow_responses() -> list[httpx.Response]:
        """Return start + connected responses for device pairing."""
        return [
            httpx.Response(
                200,
                json={
                    "pair_code": "ABCD-EFGH",
                    "device_secret": "device-secret",
                    "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                    "expires_at": "2026-09-26T12:10:00Z",
                    "poll_interval_seconds": 3,
                },
            ),
            httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": "secret-123",
                    "namespace": "a1b2c3d4",
                    "owner_user_id": "@alice:mindroom.chat",
                    "connection": {
                        "id": "conn-1",
                        "client_name": "devbox",
                        "fingerprint": "sha256:abc",
                        "created_at": "2026-02-27T12:00:00Z",
                        "last_seen_at": "2026-02-27T12:00:00Z",
                        "revoked_at": None,
                    },
                },
            ),
        ]

    def test_connect_persists_local_provisioning_credentials(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Successful pairing should write provisioning credentials to .env."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "models: {}\nagents: {}\nrouter:\n  model: default\n"
            "administrators:\n"
            f"  - {OWNER_MATRIX_USER_ID_PLACEHOLDER}\n"
            "room_defaults:\n"
            "  invite_users:\n"
            f"    - {OWNER_MATRIX_USER_ID_PLACEHOLDER}\n"
            "  admins:\n"
            f"    - {OWNER_MATRIX_USER_ID_PLACEHOLDER}\n",
        )
        monkeypatch.setattr("mindroom.cli.connect.socket.gethostname", lambda: "devbox")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )

        assert result.exit_code == 0
        assert "https://chat.example/connect?code=ABCD-EFGH" in result.output
        assert "ABCD-EFGH" in result.output
        assert "Approved by @alice:mindroom.chat." in result.output
        assert "Connected." in result.output
        env_content = (tmp_path / ".env").read_text()
        assert "MINDROOM_PROVISIONING_URL=https://provisioning.example" in env_content
        assert "MINDROOM_LOCAL_CLIENT_ID=client-123" in env_content
        assert "MINDROOM_LOCAL_CLIENT_SECRET=secret-123" in env_content
        assert "MINDROOM_NAMESPACE=a1b2c3d4" in env_content
        assert f"{OWNER_MATRIX_USER_ID_ENV}=@alice:mindroom.chat" in env_content
        parsed_config = yaml.safe_load(cfg.read_text())
        assert parsed_config["administrators"] == ["@alice:mindroom.chat"]
        assert parsed_config["room_defaults"] == {
            "invite_users": ["@alice:mindroom.chat"],
            "admins": ["@alice:mindroom.chat"],
        }

    def test_connect_path_overrides_env_and_config_target(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--path should control where .env is written and which config gets placeholder updates."""
        default_cfg = tmp_path / "default" / "config.yaml"
        default_cfg.parent.mkdir(parents=True, exist_ok=True)
        default_cfg.write_text(_OWNER_PLACEHOLDER_CONFIG)
        target_cfg = tmp_path / "custom" / "config.yaml"
        target_cfg.parent.mkdir(parents=True, exist_ok=True)
        target_cfg.write_text(_OWNER_PLACEHOLDER_CONFIG)
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            [
                "connect",
                "--provisioning-url",
                "https://provisioning.example",
                "--path",
                str(target_cfg),
            ],
            default_cfg,
        )

        assert result.exit_code == 0
        assert (target_cfg.parent / ".env").exists()
        assert not (default_cfg.parent / ".env").exists()
        updated_target_config = target_cfg.read_text()
        unchanged_default_config = default_cfg.read_text()
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER not in updated_target_config
        assert "@alice:mindroom.chat" in updated_target_config
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER in unchanged_default_config

    def test_connect_no_persist_prints_exports(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--no-persist-env should print export commands and avoid writing .env."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            [
                "connect",
                "--provisioning-url",
                "https://provisioning.example",
                "--no-persist-env",
            ],
            cfg,
        )

        assert result.exit_code == 0
        assert "export MINDROOM_PROVISIONING_URL=https://provisioning.example" in result.output
        assert "export MINDROOM_LOCAL_CLIENT_ID=client-123" in result.output
        assert "export MINDROOM_LOCAL_CLIENT_SECRET=secret-123" in result.output
        assert "export MINDROOM_NAMESPACE=a1b2c3d4" in result.output
        assert "export MINDROOM_OWNER_USER_ID=@alice:mindroom.chat" in result.output
        assert "Owner user ID from pairing: @alice:mindroom.chat" in result.output
        assert not (tmp_path / ".env").exists()

    def test_connect_no_persist_shell_quotes_export_values(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Printed exports must remain one literal shell value."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        provisioning_url = "https://x.test/[red]a b;$(id)[/red]"
        client_secret = "x" * 120
        responses = [
            httpx.Response(
                200,
                json={
                    "pair_code": "ABCD-EFGH",
                    "device_secret": "device-secret",
                    "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                    "expires_at": "2026-09-26T12:10:00Z",
                    "poll_interval_seconds": 3,
                },
            ),
            httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": client_secret,
                    "namespace": "a1b2c3d4",
                    "owner_user_id": "@alice:mindroom.chat",
                },
            ),
        ]
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            [
                "connect",
                "--provisioning-url",
                provisioning_url,
                "--no-persist-env",
            ],
            cfg,
        )

        assert result.exit_code == 0
        assert f"  export MINDROOM_PROVISIONING_URL='{provisioning_url}'" in result.output.splitlines()
        assert "export MINDROOM_LOCAL_CLIENT_ID=client-123" in result.output
        assert f"  export MINDROOM_LOCAL_CLIENT_SECRET={client_secret}" in result.output.splitlines()
        assert "export MINDROOM_NAMESPACE=a1b2c3d4" in result.output

    def test_connect_uses_runtime_env_default_provisioning_url(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Provisioning URL default should be read at command runtime."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        monkeypatch.setenv("MINDROOM_PROVISIONING_URL", "https://env-provisioning.example")

        called: list[str] = []

        def _fake_post(url: str, **_kwargs: object) -> httpx.Response:
            called.append(url)
            if "start" in url:
                return httpx.Response(
                    200,
                    json={
                        "pair_code": "ABCD-EFGH",
                        "device_secret": "device-secret",
                        "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                        "expires_at": "2026-09-26T12:10:00Z",
                        "poll_interval_seconds": 3,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": "secret-123",
                    "namespace": "a1b2c3d4",
                    "owner_user_id": "@alice:mindroom.chat",
                },
            )

        monkeypatch.setattr("mindroom.cli.connect._httpx_post", _fake_post)
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(["connect", "--no-persist-env"], cfg)

        assert result.exit_code == 0
        assert called[0] == "https://env-provisioning.example/v1/local-mindroom/pair/device/start"
        assert "export MINDROOM_PROVISIONING_URL=https://env-provisioning.example" in result.output
        assert "export MINDROOM_NAMESPACE=a1b2c3d4" in result.output
        assert "export MINDROOM_OWNER_USER_ID=@alice:mindroom.chat" in result.output
        assert "Owner user ID from pairing: @alice:mindroom.chat" in result.output

    def test_connect_warns_when_owner_user_id_is_malformed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Malformed owner_user_id should warn and skip placeholder replacement."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_OWNER_PLACEHOLDER_CONFIG)
        responses = [
            httpx.Response(
                200,
                json={
                    "pair_code": "ABCD-EFGH",
                    "device_secret": "device-secret",
                    "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                    "expires_at": "2026-09-26T12:10:00Z",
                    "poll_interval_seconds": 3,
                },
            ),
            httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": "secret-123",
                    "namespace": "a1b2c3d4",
                    "owner_user_id": "not-a-mxid",
                },
            ),
        ]
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )

        assert result.exit_code == 0
        assert "malformed owner_user_id" in normalize_console_output(result.output)
        env_content = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "MINDROOM_OWNER_USER_ID=" not in env_content
        updated_config = cfg.read_text()
        assert OWNER_MATRIX_USER_ID_PLACEHOLDER in updated_config

    def test_connect_warns_when_namespace_is_malformed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Malformed namespace should warn."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = [
            httpx.Response(
                200,
                json={
                    "pair_code": "ABCD-EFGH",
                    "device_secret": "device-secret",
                    "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                    "expires_at": "2026-09-26T12:10:00Z",
                    "poll_interval_seconds": 3,
                },
            ),
            httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": "secret-123",
                    "namespace": "Bad_Namespace",
                    "owner_user_id": "@alice:mindroom.chat",
                },
            ),
        ]
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )

        assert result.exit_code == 0
        assert "malformed namespace" in normalize_console_output(result.output)

    def test_connect_verifies_provisioning_tls_when_matrix_ssl_verify_is_false(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """MATRIX_SSL_VERIFY covers only the homeserver, so pairing still verifies the service that names the owner."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")

        calls: list[dict[str, object]] = []

        def _fake_post(url: str, **kwargs: object) -> httpx.Response:
            calls.append(kwargs)
            if "start" in url:
                return httpx.Response(
                    200,
                    json={
                        "pair_code": "ABCD-EFGH",
                        "device_secret": "device-secret",
                        "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                        "expires_at": "2026-09-26T12:10:00Z",
                        "poll_interval_seconds": 3,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "connected",
                    "client_id": "client-123",
                    "client_secret": "secret-123",
                    "namespace": "a1b2c3d4",
                    "owner_user_id": "@alice:mindroom.chat",
                },
            )

        monkeypatch.setattr(httpx, "post", _fake_post)
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            [
                "connect",
                "--provisioning-url",
                "https://provisioning.example",
                "--no-persist-env",
            ],
            cfg,
            env={"MATRIX_SSL_VERIFY": "false"},
        )

        assert result.exit_code == 0, result.output
        # httpx verifies certificates unless told otherwise.
        assert [kwargs.get("verify", True) for kwargs in calls] == [True, True]

    def test_connect_pair_code_option_removed(self, tmp_path: Path) -> None:
        """--pair-code should exit with code 2 (option removed)."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")

        result = _invoke_with_runtime(
            ["connect", "--pair-code", "ABCD-EFGH", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )

        assert result.exit_code == 2

    def test_connect_open_browser_opens_approve_url(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--open-browser should call webbrowser.open with the approve URL."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        opened_urls: list[str] = []
        monkeypatch.setattr("mindroom.cli.connect.webbrowser.open", lambda url: opened_urls.append(url))

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example", "--open-browser"],
            cfg,
        )

        assert result.exit_code == 0
        assert opened_urls == ["https://chat.example/connect?code=ABCD-EFGH"]

    def test_connect_exits_on_approval_timeout(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Connect exits with timeout message when session expires without renewal."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = [
            httpx.Response(
                200,
                json={
                    "pair_code": "ABCD-EFGH",
                    "device_secret": "device-secret",
                    "approve_url": "https://chat.example/connect?code=ABCD-EFGH",
                    "expires_at": "2026-09-26T12:10:00Z",
                    "poll_interval_seconds": 3,
                },
            ),
            httpx.Response(200, json={"status": "expired"}),
        ]
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
        )

        assert result.exit_code == 1
        assert "Approval timed out" in result.output
        assert "Run the command again to get a new link" in result.output

    def test_connect_refuses_to_repair_a_connected_machine_without_a_terminal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Non-interactive callers such as the macOS app need --force; nothing is contacted otherwise."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        env_path = tmp_path / ".env"
        env_path.write_text("MINDROOM_LOCAL_CLIENT_ID=old-id\nMINDROOM_LOCAL_CLIENT_SECRET=old-secret\n")
        posts: list[str] = []
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: False)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda url, **_kw: posts.append(url))

        result = _invoke_with_runtime(["connect", "--provisioning-url", "https://provisioning.example"], cfg)

        assert result.exit_code == _CONNECT_ALREADY_CONNECTED_EXIT_CODE == 3
        output = normalize_console_output(result.output)
        assert "already connected" in output
        assert "new agent namespace" in output
        assert "mindroom connect --force" in output
        assert "Pair again?" not in output
        assert posts == []
        assert env_path.read_text() == "MINDROOM_LOCAL_CLIENT_ID=old-id\nMINDROOM_LOCAL_CLIENT_SECRET=old-secret\n"

    @pytest.mark.parametrize("interactive", [False, True])
    def test_connect_force_repairs_a_connected_machine_without_asking(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        interactive: bool,
    ) -> None:
        """--force warns and pairs again without a prompt, with or without a terminal."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        (tmp_path / ".env").write_text("MINDROOM_LOCAL_CLIENT_ID=old-id\nMINDROOM_LOCAL_CLIENT_SECRET=old-secret\n")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: interactive)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example", "--force"],
            cfg,
            # A terminal still confirms the approving account after pairing.
            input="y\n",
        )

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "already connected" in output
        assert "new agent namespace" in output
        assert "Pair again?" not in output
        assert "--force" not in output
        assert "MINDROOM_LOCAL_CLIENT_ID=client-123" in (tmp_path / ".env").read_text()

    def test_connect_asks_before_repairing_in_a_terminal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Interactive users confirm before pairing again; declining leaves the connection untouched."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        env_path = tmp_path / ".env"
        env_path.write_text("MINDROOM_LOCAL_CLIENT_ID=old-id\nMINDROOM_LOCAL_CLIENT_SECRET=old-secret\n")
        posts: list[str] = []
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: True)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda url, **_kw: posts.append(url))

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
            input="n\n",
        )

        assert result.exit_code == 1
        assert "Pair again?" in result.output
        assert posts == []
        assert "MINDROOM_LOCAL_CLIENT_ID=old-id" in env_path.read_text()

    def test_connect_reports_runtime_resolution_errors(self, tmp_path: Path) -> None:
        """A runtime that cannot be resolved prints an error instead of a traceback."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")

        with patch("mindroom.cli.main.activate_cli_runtime", side_effect=ValueError("bad runtime")):
            result = _invoke_with_runtime(["connect", "--provisioning-url", "https://provisioning.example"], cfg)

        assert result.exit_code == 1
        assert "Error: bad runtime" in result.output

    @pytest.mark.parametrize(("answer", "saved"), [("n\n", False), ("\n", True), ("y\n", True)])
    def test_connect_asks_whether_the_approving_account_is_yours(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answer: str,
        saved: bool,
    ) -> None:
        """A terminal saves the approving account on yes or a bare Enter; no saves nothing and fails."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text(_OWNER_PLACEHOLDER_CONFIG)
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: True)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(
            ["connect", "--provisioning-url", "https://provisioning.example"],
            cfg,
            input=answer,
        )

        output = normalize_console_output(result.output)
        assert "Approved by @alice:mindroom.chat." in output
        assert "Is this your account? [Y/n]" in output
        assert (tmp_path / ".env").exists() is saved
        assert (OWNER_MATRIX_USER_ID_PLACEHOLDER in cfg.read_text()) is not saved
        if saved:
            assert result.exit_code == 0, result.output
        else:
            assert result.exit_code == 1
            assert "Credentials discarded" in output
            assert "MindRoom Chat → Settings → Local MindRoom" in output

    def test_connect_treats_an_interrupted_confirmation_as_no(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """EOF or Ctrl+C at the approver prompt discards the credentials with the revoke hint, not a bare abort."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: True)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(["connect", "--provisioning-url", "https://provisioning.example"], cfg, input="")

        assert result.exit_code == 1
        output = normalize_console_output(result.output)
        assert "Aborted" not in output
        assert "Credentials discarded" in output
        assert "MindRoom Chat → Settings → Local MindRoom" in output
        assert not (tmp_path / ".env").exists()

    def test_connect_does_not_ask_about_the_approving_account_without_a_terminal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The macOS app and services get the approving account printed instead of a prompt."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        responses = self._device_flow_responses()
        monkeypatch.setattr("mindroom.cli.main._stdin_is_interactive", lambda: False)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(["connect", "--provisioning-url", "https://provisioning.example"], cfg)

        assert result.exit_code == 0, result.output
        output = normalize_console_output(result.output)
        assert "Approved by @alice:mindroom.chat." in output
        assert "Is this your account?" not in output
        assert "MINDROOM_LOCAL_CLIENT_ID=client-123" in (tmp_path / ".env").read_text()

    def test_connect_refuses_to_pair_a_self_hosted_homeserver(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without a provisioning URL, a self-hosted homeserver is told how to register agents instead."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        env_path = tmp_path / ".env"
        env_path.write_text("MATRIX_HOMESERVER=https://matrix.example.org\n")
        posts: list[str] = []
        monkeypatch.delenv("MINDROOM_PROVISIONING_URL", raising=False)
        monkeypatch.delenv("MATRIX_HOMESERVER", raising=False)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda url, **_kw: posts.append(url))

        result = _invoke_with_runtime(["connect"], cfg)

        assert result.exit_code == 1
        output = normalize_console_output(result.output)
        assert "hosted mindroom.chat" in output
        assert "MATRIX_REGISTRATION_TOKEN" in output
        assert posts == []
        assert env_path.read_text() == "MATRIX_HOMESERVER=https://matrix.example.org\n"

    def test_connect_pairs_a_self_hosted_homeserver_with_an_explicit_provisioning_url(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit --provisioning-url is the operator's own provisioning service, so pairing proceeds."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        (tmp_path / ".env").write_text("MATRIX_HOMESERVER=https://matrix.example.org\n")
        responses = self._device_flow_responses()
        monkeypatch.delenv("MINDROOM_PROVISIONING_URL", raising=False)
        monkeypatch.delenv("MATRIX_HOMESERVER", raising=False)
        monkeypatch.setattr("mindroom.cli.connect._httpx_post", lambda *_a, **_kw: responses.pop(0))
        monkeypatch.setattr("mindroom.cli.connect.time.sleep", lambda _seconds: None)

        result = _invoke_with_runtime(["connect", "--provisioning-url", "https://provisioning.example"], cfg)

        assert result.exit_code == 0, result.output
        assert "MINDROOM_LOCAL_CLIENT_ID=client-123" in (tmp_path / ".env").read_text()


# ---------------------------------------------------------------------------
# mindroom local-stack-setup
# ---------------------------------------------------------------------------


class TestLocalStackSetup:
    """Tests for `mindroom local-stack-setup`."""

    @staticmethod
    def _fake_docker(
        monkeypatch: pytest.MonkeyPatch,
        *,
        returncode: int = 0,
        stderr: str = "",
        status: int = 200,
    ) -> None:
        """Answer every docker command with ``returncode`` and every health probe with ``status``, without waiting."""
        monkeypatch.setattr("mindroom.cli.local_stack.sys.platform", "linux")
        monkeypatch.setattr("mindroom.cli.local_stack.shutil.which", lambda _name: "/usr/bin/docker")
        monkeypatch.setattr(
            "mindroom.cli.local_stack._httpx_get",
            lambda *_a, **_kw: httpx.Response(status, json={"versions": ["v1.1"]}),
        )
        # Each clock read moves 30 seconds, so the 60 second health wait probes once before it gives up.
        clock = iter(range(0, 10_000, 30))
        monkeypatch.setattr(
            "mindroom.cli.local_stack.time",
            SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _seconds: None),
        )
        monkeypatch.setattr(
            "mindroom.cli.local_stack.subprocess.run",
            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode, stdout="", stderr=stderr),
        )

    def test_prints_paths_urls_and_commands_whole_on_one_line(
        self,
        narrow_markup_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Each path, homeserver, server name, and command to copy prints as written, whole on one line."""
        synapse_dir = narrow_markup_dir / "matrix"
        synapse_dir.mkdir()
        (synapse_dir / "docker-compose.yml").write_text("services: {}\n")
        cfg = narrow_markup_dir / "config.yaml"
        storage_path = narrow_markup_dir / "mindroom_data"
        homeserver = f"http://localhost:8008{narrow_markup_dir}"
        server_name = f"[work].{'a-server-name-label-' * 4}example"
        container = f"mindroom-chat-{'a-long-container-name-' * 3}"
        self._fake_docker(monkeypatch)
        setup = ["local-stack-setup", "--synapse-dir", str(synapse_dir), "--homeserver-url", homeserver]

        persisted = _invoke_with_runtime(
            [*setup, "--server-name", server_name, "--chat-container-name", container],
            cfg,
            storage_path=storage_path,
        )
        printed = _invoke_with_runtime([*setup, "--no-persist-env"], cfg, storage_path=storage_path)

        assert persisted.exit_code == 0, persisted.output
        lines = persisted.output.splitlines()
        assert f"Starting Synapse stack from {synapse_dir}..." in lines
        assert any(line.startswith(f"Waiting for Synapse: {homeserver}/") for line in lines), lines
        assert f"MindRoom Chat config written: {storage_path / 'local' / 'chat-config.json'}" in lines
        assert f"  Synapse: {homeserver}" in lines
        assert f"  Server:  {server_name}" in lines
        assert f"  Env:     {narrow_markup_dir / '.env'}" in lines
        assert f"  docker rm -f {container}" in lines
        assert f"  cd {synapse_dir} && docker compose down" in lines
        assert (
            f"  MATRIX_HOMESERVER={homeserver} MATRIX_SERVER_NAME=localhost uv run mindroom run"
            in printed.output.splitlines()
        )

    def test_prints_failures_whole_on_one_line(self, narrow_markup_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A bad homeserver URL, a missing compose file, a failed command, and an unhealthy service print whole."""
        synapse_dir = narrow_markup_dir / "matrix"
        synapse_dir.mkdir()
        cfg = narrow_markup_dir / "config.yaml"
        text = str(narrow_markup_dir)
        homeserver = f"http://localhost:8008{text}"
        setup = ["local-stack-setup", "--synapse-dir", str(synapse_dir)]

        def lines(*args: str) -> list[str]:
            return _invoke_with_runtime([*setup, *args], cfg).output.splitlines()

        self._fake_docker(monkeypatch, returncode=1, stderr=f"Cannot start {text}", status=503)
        invalid = lines("--homeserver-url", text)
        missing = lines()
        (synapse_dir / "docker-compose.yml").write_text("services: {}\n")
        failed = lines()
        unhealthy = lines("--skip-synapse", "--homeserver-url", homeserver)

        assert f"Error: Invalid homeserver URL: {text}" in invalid
        assert f"Error: Synapse compose file not found: {synapse_dir / 'docker-compose.yml'}" in missing
        assert f"Error: Failed to start Synapse stack: Cannot start {text}" in failed
        assert any(line.startswith(f"Error: Synapse did not become healthy at {homeserver}/") for line in unhealthy)

    def test_starts_synapse_and_chat_containers(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Command starts Synapse compose and the MindRoom Chat container."""
        synapse_dir = tmp_path / "matrix"
        synapse_dir.mkdir()
        (synapse_dir / "docker-compose.yml").write_text("services: {}\n")
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        storage_path = tmp_path / "mindroom_data"
        monkeypatch.setattr("mindroom.cli.local_stack.sys.platform", "linux")
        monkeypatch.setattr("mindroom.cli.local_stack.shutil.which", lambda _name: "/usr/bin/docker")
        monkeypatch.setattr(
            "mindroom.cli.local_stack._httpx_get",
            lambda *_a, **_kw: httpx.Response(200, json={"versions": ["v1.1"]}),
        )
        monkeypatch.setattr("mindroom.cli.local_stack.time.sleep", lambda *_a, **_kw: None)

        commands: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr("mindroom.cli.local_stack.subprocess.run", _fake_run)

        result = _invoke_with_runtime(
            [
                "local-stack-setup",
                "--synapse-dir",
                str(synapse_dir),
                "--chat-port",
                "18080",
                "--chat-container-name",
                "mindroom-chat-test",
            ],
            cfg,
            storage_path=storage_path,
        )

        assert result.exit_code == 0
        assert ["docker", "compose", "up", "-d"] in commands
        assert any(cmd[:3] == ["docker", "rm", "-f"] for cmd in commands)
        assert any(cmd[:3] == ["docker", "run", "-d"] for cmd in commands)
        assert any(cmd[-1] == "ghcr.io/mindroom-ai/mindroom-chat:latest" for cmd in commands)

        chat_config = storage_path / "local" / "chat-config.json"
        assert chat_config.exists()
        config = json.loads(chat_config.read_text())
        assert config["homeserverList"] == ["http://localhost:8008"]
        assert config["featuredCommunities"]["rooms"] == ["#lobby:localhost"]

        env_path = tmp_path / ".env"
        assert env_path.exists()
        env_content = env_path.read_text()
        assert "MATRIX_HOMESERVER=http://localhost:8008" in env_content
        # A plain-HTTP homeserver needs no TLS override, which would also apply to a hosted homeserver set later.
        assert "MATRIX_SSL_VERIFY" not in env_content
        assert "MATRIX_SERVER_NAME=localhost" in env_content
        assert "Local stack is ready." in result.output

    def test_skip_synapse_skips_compose_start(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """--skip-synapse should not run docker compose up."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        storage_path = tmp_path / "mindroom_data"
        monkeypatch.setattr("mindroom.cli.local_stack.sys.platform", "linux")
        monkeypatch.setattr("mindroom.cli.local_stack.shutil.which", lambda _name: "/usr/bin/docker")
        monkeypatch.setattr(
            "mindroom.cli.local_stack._httpx_get",
            lambda *_a, **_kw: httpx.Response(200, json={"versions": ["v1.1"]}),
        )
        monkeypatch.setattr("mindroom.cli.local_stack.time.sleep", lambda *_a, **_kw: None)

        commands: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr("mindroom.cli.local_stack.subprocess.run", _fake_run)

        result = _invoke_with_runtime(["local-stack-setup", "--skip-synapse"], cfg, storage_path=storage_path)

        assert result.exit_code == 0
        assert ["docker", "compose", "up", "-d"] not in commands
        assert ["docker", "rm", "-f", "mindroom-chat-local"] in commands
        assert any(cmd[:3] == ["docker", "run", "-d"] for cmd in commands)

    @pytest.mark.parametrize(
        ("homeserver_url", "expected_env"),
        [
            (
                "http://localhost:8008",
                {"MATRIX_HOMESERVER": "http://localhost:8008", "MATRIX_SERVER_NAME": "example.org"},
            ),
            (
                "https://localhost:8448",
                {
                    "MATRIX_HOMESERVER": "https://localhost:8448",
                    "MATRIX_SERVER_NAME": "example.org",
                    "MATRIX_SSL_VERIFY": "false",
                },
            ),
        ],
    )
    def test_no_persist_env_prints_command_that_runs_with_the_settings_it_would_persist(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        homeserver_url: str,
        expected_env: dict[str, str],
    ) -> None:
        """--no-persist-env writes no .env, and its printed command, run as printed, sets what the .env would hold."""
        cfg = tmp_path / "config.yaml"
        cfg.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n")
        run = subprocess.run  # The Docker stub replaces subprocess.run for every caller.
        self._fake_docker(monkeypatch)
        setup = [
            "local-stack-setup",
            "--skip-synapse",
            "--homeserver-url",
            homeserver_url,
            "--server-name",
            "example.org",
        ]

        result = _invoke_with_runtime([*setup, "--no-persist-env"], cfg, storage_path=tmp_path / "mindroom_data")

        assert result.exit_code == 0, result.output
        assert not (tmp_path / ".env").exists()
        command = next(line.strip() for line in result.output.splitlines() if line.endswith(" uv run mindroom run"))
        ran = run(
            ["sh", "-c", command.replace(" uv run mindroom run", " env")],
            env={"PATH": os.environ["PATH"]},
            capture_output=True,
            text=True,
            check=True,
        )
        ran_env = dict(line.split("=", 1) for line in ran.stdout.splitlines())
        assert {name: value for name, value in ran_env.items() if name.startswith("MATRIX_")} == expected_env
        persisted = _invoke_with_runtime(setup, cfg, storage_path=tmp_path / "mindroom_data")
        assert persisted.exit_code == 0, persisted.output
        persisted_lines = (tmp_path / ".env").read_text().splitlines()
        assert sorted(persisted_lines) == sorted(f"{name}={value}" for name, value in expected_env.items())

    def test_rejects_unsupported_platform(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Command fails on unsupported operating systems."""
        monkeypatch.setattr("mindroom.cli.local_stack.sys.platform", "win32")
        monkeypatch.setattr("mindroom.cli.local_stack.shutil.which", lambda _name: "/usr/bin/docker")

        result = runner.invoke(app, ["local-stack-setup", "--skip-synapse"])

        assert result.exit_code == 1
        assert "supports Linux and macOS only" in result.output

    def test_requires_docker_binary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Command fails when Docker is missing from PATH."""
        monkeypatch.setattr("mindroom.cli.local_stack.sys.platform", "linux")
        monkeypatch.setattr("mindroom.cli.local_stack.shutil.which", lambda _name: None)

        result = runner.invoke(app, ["local-stack-setup", "--skip-synapse"])

        assert result.exit_code == 1
        assert "Docker is required" in result.output
