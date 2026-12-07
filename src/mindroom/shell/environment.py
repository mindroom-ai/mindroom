"""Environment and Bash startup handling shared by the shell tool's launch paths."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.constants import (
    WORKSPACE_HOME_CONTRACT_ENV_NAMES,
    shell_extra_env_values,
    subprocess_path_with_prepends,
    workspace_home_identity_env,
)
from mindroom.runtime_env_policy import (
    SHELL_NON_INTERACTIVE_ENV_DEFAULTS,
    sandbox_runner_runtime_state_env,
    scrub_active_service_venv_env,
    strip_authenticated_proxy_env,
)
from mindroom.vendor_telemetry import vendor_telemetry_env_values

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.tool_system.tool_environment import ToolEnvironment

__all__ = [
    "SANDBOX_CA_FILE_ENV",
    "SANDBOX_LOADER_ENV",
    "sandbox_broker_environment",
    "sandbox_command_environment",
    "sandbox_home_environment",
    "shell_path_prepend_entries",
    "shell_subprocess_args",
    "shell_subprocess_env",
]

_LOCAL_SHELL_PASSTHROUGH_ENV_KEYS = frozenset(
    {
        "CURL_CA_BUNDLE",
        "GIT_SSL_CAINFO",
        "HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "NODE_EXTRA_CA_CERTS",
        "NO_PROXY",
        "PATH",
        "PIP_CACHE_DIR",
        "PYTHONPATH",
        "PYTHONPYCACHEPREFIX",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SHELL",
        "TMPDIR",
        "UV_CACHE_DIR",
        "USER",
        "VIRTUAL_ENV",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    },
)


SANDBOX_LOADER_ENV = ("LD_LIBRARY_PATH", "NIX_LD", "NIX_LD_LIBRARY_PATH")
_SYSTEM_ENV = frozenset(
    [
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "SHELL",
        "USER",
        *SANDBOX_LOADER_ENV,
    ],
)
SANDBOX_CA_FILE_ENV = frozenset(
    ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO", "NODE_EXTRA_CA_CERTS"],
)
_CA_ENV = SANDBOX_CA_FILE_ENV | {"SSL_CERT_DIR"}
_SANDBOX_PYTHON_ENV = frozenset(
    {"VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "UV_PROJECT_ENVIRONMENT", "UV_ACTIVE", "PYTHONHOME", "PYTHONPATH"},
)
_RESERVED_ENV = (
    _SYSTEM_ENV
    | _CA_ENV
    | _SANDBOX_PYTHON_ENV
    | SHELL_NON_INTERACTIVE_ENV_DEFAULTS.keys()
    | {
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "PYTHONPYCACHEPREFIX",
        "BASH_ENV",
        "ENV",
        "NODE_USE_ENV_PROXY",
        "GLIBC_TUNABLES",
        "GCONV_PATH",
        "LOCPATH",
        "NLSPATH",
    }
)


_BROKER_ENV = SANDBOX_CA_FILE_ENV | {
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "NODE_USE_ENV_PROXY",
}


def _extra_env_allowed(name: str) -> bool:
    name = name.upper()
    return (
        name not in _RESERVED_ENV
        and not name.endswith("_PROXY")
        and not name.startswith(("MINDROOM_", "XDG_", "GIT_CONFIG", "LD_", "DYLD_"))
    )


def sandbox_command_environment(
    process_env: Mapping[str, str],
    *,
    workspace: Path,
    workspace_writable: bool,
    full_network: bool,
    extra_env_passthrough: str | None,
    path_prepend: tuple[str, ...],
) -> dict[str, str]:
    """Start from an allowlist, never from runtime .env, plugin, CLI grant, or temporary-secret values."""
    allowed = _SYSTEM_ENV | _CA_ENV if full_network else _SYSTEM_ENV
    values = {name: value for name, value in process_env.items() if name in allowed}
    passed = shell_extra_env_values(extra_env_passthrough=extra_env_passthrough, process_env=process_env)
    values.update({name: value for name, value in passed.items() if _extra_env_allowed(name)})
    values["PATH"] = (
        subprocess_path_with_prepends(values.get("PATH", os.defpath), prepend_entries=path_prepend) or os.defpath
    )
    if workspace_writable:
        values.update(sandbox_home_environment(workspace))
    values["MINDROOM_AGENT_WORKSPACE"] = str(workspace)
    values.update(SHELL_NON_INTERACTIVE_ENV_DEFAULTS)
    values.update(vendor_telemetry_env_values())
    env = scrub_active_service_venv_env(values, process_env=process_env)
    env["PATH"] = (
        os.pathsep.join(
            str(Path(entry).resolve()) for entry in env["PATH"].split(os.pathsep) if Path(entry).is_absolute()
        )
        or os.defpath
    )
    return env


def sandbox_home_environment(home: Path) -> dict[str, str]:
    """Keep sandbox cache paths under the selected private home."""
    cache = home / ".cache"
    return {
        **workspace_home_identity_env(home),
        "XDG_CACHE_HOME": str(cache),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "UV_CACHE_DIR": str(cache / "uv"),
        "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
    }


def sandbox_broker_environment(broker_env: Mapping[str, str]) -> dict[str, str]:
    """Keep the network and Git settings supplied by the trusted local broker."""
    return {
        name: value
        for name, value in broker_env.items()
        if name in _BROKER_ENV or name.startswith("GIT_CONFIG_") or _extra_env_allowed(name)
    }


def shell_path_prepend_entries(shell_path_prepend: str | None) -> tuple[str, ...]:
    """Parse configured shell PATH prefixes."""
    if shell_path_prepend is None:
        return ()
    return tuple(part.strip() for part in re.split(r"[\n,]+", shell_path_prepend) if part.strip())


def _workspace_home_contract_env_from_process_env(base_process_env: dict[str, str]) -> dict[str, str]:
    """Return MindRoom-owned workspace env only when the full workspace contract is present."""
    workspace = base_process_env.get("MINDROOM_AGENT_WORKSPACE")
    if not workspace or base_process_env.get("HOME") != workspace:
        return {}

    expected_identity = workspace_home_identity_env(workspace)
    if any(base_process_env.get(name) != value for name, value in expected_identity.items()):
        return {}

    return {key: value for key, value in base_process_env.items() if key in WORKSPACE_HOME_CONTRACT_ENV_NAMES}


def shell_subprocess_env(
    runtime_env: Mapping[str, str],
    *,
    call_environment: ToolEnvironment,
    base_process_env: dict[str, str] | None = None,
    shell_path_prepend: str | None = None,
    workspace_dir: Path | None = None,
    resolved_workspace_dir: Path | None = None,
    process_environ: Mapping[str, str] | None = None,
    interactive: bool = False,
    in_sandbox_request: bool = False,
    sandbox: bool = False,
) -> dict[str, str]:
    """Build the env passed to shell subprocesses.

    ``call_environment`` is the call's own environment, applied over ``runtime_env``; the variables it removes stay
    away from the command even where the base environment would give them, while the workspace variables, ``PATH``
    entries, and telemetry settings MindRoom adds here still apply. ``process_environ`` is the environment of the
    process the command runs from, by default this one's.
    """
    environ = os.environ if process_environ is None else process_environ
    env = {key: value for key, value in environ.items() if key in _LOCAL_SHELL_PASSTHROUGH_ENV_KEYS}
    if base_process_env is not None:
        env.update({key: value for key, value in base_process_env.items() if key in _LOCAL_SHELL_PASSTHROUGH_ENV_KEYS})
    if not in_sandbox_request:
        # Scrub ambient proxies only: explicitly passed or injected proxies are part of the call's configuration.
        env = strip_authenticated_proxy_env(env)
    if not interactive:
        env.update(SHELL_NON_INTERACTIVE_ENV_DEFAULTS)
    env.update(call_environment.applied(runtime_env, base_process_env or {}))
    for name in call_environment.removed:
        env.pop(name, None)
    workspace_home_contract = (
        _workspace_home_contract_env_from_process_env(base_process_env) if base_process_env is not None else {}
    )
    env.update(workspace_home_contract)
    if not workspace_home_contract:
        if resolved_workspace_dir is not None:
            env["MINDROOM_AGENT_WORKSPACE"] = str(resolved_workspace_dir)
        elif workspace_dir is not None:
            # Local (non-worker) execution keeps the host HOME, but the workspace
            # env var is still promised to agents, so export it from workspace_dir.
            env["MINDROOM_AGENT_WORKSPACE"] = str(workspace_dir.expanduser().resolve())

    path_value = subprocess_path_with_prepends(
        env.get("PATH"),
        prepend_entries=(*call_environment.path_prepend, *shell_path_prepend_entries(shell_path_prepend)),
    )
    if path_value is None:
        env.pop("PATH", None)
    else:
        env["PATH"] = path_value
    env.update(vendor_telemetry_env_values())
    if sandbox:
        # Keep runner state available for validation, and keep runner Python settings out of sandbox commands.
        blocked = _SANDBOX_PYTHON_ENV | sandbox_runner_runtime_state_env(env).keys()
        env = {name: value for name, value in env.items() if name not in blocked}
    # The ambient allowlist and shell passthrough already exclude uv runner settings. Values here
    # may have come from explicit request or workspace-hook overlays, not the runner's process env.
    return scrub_active_service_venv_env(env)


def _login_bash_command_index(args: list[str]) -> int | None:
    """Return the command index for `bash -lc ...` style invocations."""
    if not args or Path(args[0]).name != "bash":
        return None

    login_shell = False
    command_index: int | None = None
    for index, arg in enumerate(args[1:], start=1):
        if arg == "--":
            break
        if not arg.startswith("-"):
            break
        if arg in {"-l", "--login"}:
            login_shell = True
            continue
        if arg.startswith("--"):
            continue
        if "l" in arg:
            login_shell = True
        if "c" in arg:
            command_index = index + 1
            break

    if not login_shell or command_index is None or command_index >= len(args):
        return None
    return command_index


def _restore_env_exports_for_login_shell(env: dict[str, str]) -> str:
    """Return shell exports that restore env values commonly reset by login startup."""
    path_value = env.get("PATH")
    if path_value is None:
        return ""
    return f"export PATH={shlex.quote(path_value)}; "


def shell_subprocess_args(args: list[str], env: dict[str, str]) -> list[str]:
    """Return argv adjusted for shell startup files that rewrite env overlays."""
    command_index = _login_bash_command_index(args)
    if command_index is None:
        return args

    env_restore = _restore_env_exports_for_login_shell(env)
    if not env_restore:
        return args

    adjusted_args = list(args)
    # Login bash can reset PATH in /etc/profile after subprocess env is applied.
    # Restore MindRoom's captured execution PATH without re-sourcing workspace hooks.
    adjusted_args[command_index] = env_restore + adjusted_args[command_index]
    return adjusted_args
