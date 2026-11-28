"""Where minimal Bash runs and how its commands reach this MindRoom's CLI routes.

Minimal Bash is the agent's own shell. When that shell runs in MindRoom, the agent
is fully trusted (see docs/architecture/security-posture.md) and the CLI calls the
local API address. Otherwise the agent's ordinary worker calls MindRoom back over
the network, so the API must refuse requests without credentials.
"""

from __future__ import annotations

import ipaddress
import os
import shlex
import sys
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.constants import SHELL_EXECUTION_TOOL_NAMES
from mindroom.runtime_state import get_api_server_address
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import config_plugins
from mindroom.tools.shell import shell_refuses_commands
from mindroom.workers.backend_kinds import WorkerBackendKind, worker_backend_kind
from mindroom.workers.backends.docker_config import DOCKER_HOST_ALIAS

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["agent_cli_shell_env", "minimal_shell_problems", "reachable_shell_toolkits"]

_PRIMARY_URL_ENV = "MINDROOM_AGENT_CLI_PRIMARY_URL"
_GATEWAY_URL_ENV = "MINDROOM_SCRIPT_GATEWAY_URL"
# Run the CLI with this interpreter wherever the installer put console scripts; `-P` keeps a
# `mindroom` directory in the shell's working directory from shadowing the installed package.
_LAUNCHER = (
    f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -P -c "
    f'{shlex.quote("import sys; from mindroom.agent_cli.main import main; sys.exit(main())")} "$@"\n'
)


def _shell_runs_in_primary(config: Config, runtime_paths: RuntimePaths, agent_name: str, toolkit: str) -> bool:
    tools = config_plugins(config, runtime_paths).tools
    return not resolve_agent_tools(config, agent_name, tools).runs_in_worker(
        toolkit,
        tool_placement(runtime_paths, tools),
    )


def _local_bin_dir(runtime_paths: RuntimePaths) -> str:
    """Return a private directory exposing only `mindroom-agent`, not MindRoom's interpreter and dependencies.

    It lives in MindRoom's own storage rather than shared temp, where another local user
    could recreate the name with their own programs after a temp cleaner removed it.
    """
    bin_dir = runtime_paths.storage_root / "agent_cli_bin"
    launcher = bin_dir / "mindroom-agent"
    # A launcher left by an earlier installation runs that installation's interpreter, and one
    # that lost its exec bit (a crash before `chmod`, a restore without modes) fails every command.
    if not launcher.is_file() or launcher.read_text() != _LAUNCHER or not os.access(launcher, os.X_OK):
        bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        launcher.write_text(_LAUNCHER)
        launcher.chmod(0o700)
    return str(bin_dir)


def _safe_origin(value: str) -> str:
    """Require a concrete HTTP origin, without credential, query or path injection."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(value)
    _ = parsed.port
    return value.rstrip("/")


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _worker_primary_url(runtime_paths: RuntimePaths) -> str | None:
    """Return the MindRoom API origin as reached from inside a worker, when it is known.

    An explicit setting wins. Next comes the origin of an isolated script gateway served
    by this primary's gateway-only listener, which also serves the CLI routes to workers
    kept off the general API. Otherwise the running API's address is used, through the
    Docker host alias when it listens on every interface. Raises ValueError for a
    malformed setting.
    """
    if configured := runtime_paths.env_value(_PRIMARY_URL_ENV):
        return _safe_origin(configured)
    gateway = urlsplit((runtime_paths.env_value(_GATEWAY_URL_ENV) or "").strip())
    if (
        runtime_paths.env_flag("MINDROOM_SCRIPT_GATEWAY_ISOLATED")
        and runtime_paths.env_value("MINDROOM_SCRIPT_GATEWAY_PORT")
        # A path prefix means a proxy in front of the listener, which may not route the CLI routes.
        and gateway.path.rstrip("/") == "/api/script-gateway"
    ):
        return _safe_origin(f"{gateway.scheme}://{gateway.netloc}")
    api_address = get_api_server_address()
    if api_address is None or _loopback(api_address.host):
        return None
    host = api_address.host
    if host in {"0.0.0.0", "::"}:  # noqa: S104
        if worker_backend_kind(runtime_paths) is not WorkerBackendKind.DOCKER:
            return None
        host = DOCKER_HOST_ALIAS
    return _safe_origin(f"http://{f'[{host}]' if ':' in host else host}:{api_address.port}")


def _worker_problems(runtime_paths: RuntimePaths) -> list[str]:
    problems = []
    # Worker shells reach the MindRoom API, so it must not be open.
    if not runtime_paths.env_value("MINDROOM_API_KEY"):
        problems.append(
            "Set `MINDROOM_API_KEY` to a long random secret, because minimal-mode worker shells can reach "
            "the MindRoom API; the dashboard then asks for this key.",
        )
    if runtime_paths.env_flag("OPENAI_COMPAT_ALLOW_UNAUTHENTICATED"):
        problems.append(
            "Unset `OPENAI_COMPAT_ALLOW_UNAUTHENTICATED`, because worker shells could run agents through "
            "the unauthenticated OpenAI-compatible API.",
        )
    try:
        primary_url = _worker_primary_url(runtime_paths)
    except ValueError:
        problems.append(f"Set `{_PRIMARY_URL_ENV}` to a plain `http(s)://host:port` origin.")
    else:
        if primary_url is None:
            problems.append(
                f"Set `{_PRIMARY_URL_ENV}` to the MindRoom API origin as reached from inside worker shells.",
            )
    return problems


def _default_shell_toolkit(config: Config, runtime_paths: RuntimePaths, agent_name: str) -> str:
    tools = config_plugins(config, runtime_paths).tools
    names = resolve_agent_tools(config, agent_name, tools).tool_names
    return "code_execution" if "shell" not in names and "code_execution" in names else "shell"


def reachable_shell_toolkits(config: Config, runtime_paths: RuntimePaths, agent_name: str) -> frozenset[str]:
    """Find the configured execution toolkits whose placement can reach the CLI API."""
    tools = config_plugins(config, runtime_paths).tools
    names = resolve_agent_tools(config, agent_name, tools).tool_names
    return frozenset(
        name
        for name in SHELL_EXECUTION_TOOL_NAMES.intersection(names)
        if not minimal_shell_problems(config, runtime_paths, agent_name, toolkit=name)
    )


def minimal_shell_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    *,
    toolkit: str | None = None,
) -> list[str]:
    """Return what keeps minimal Bash from reaching MindRoom where this agent's shell runs, each phrased as its fix."""
    # Only this process's API serves the response grants, wherever the shell runs.
    if get_api_server_address() is None:
        return ["Run MindRoom with its API server (without `--no-api`), because the CLI calls back through it."]
    toolkit = toolkit or _default_shell_toolkit(config, runtime_paths, agent_name)
    if not _shell_runs_in_primary(config, runtime_paths, agent_name, toolkit):
        return _worker_problems(runtime_paths)
    if shell_refuses_commands(runtime_paths, allow_without_worker=config.defaults.allow_shell_without_worker):
        return [
            f"Route `{toolkit}` to a worker or set `defaults.allow_shell_without_worker: true`, "
            "because the shell refuses commands in MindRoom's own process.",
        ]
    return []


def agent_cli_shell_env(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    token: str,
    *,
    toolkit: str | None = None,
) -> AgentCliShellEnv:
    """Return the CLI environment for one response's commands, once `minimal_shell_problems` found none."""
    toolkit = toolkit or _default_shell_toolkit(config, runtime_paths, agent_name)
    if _shell_runs_in_primary(config, runtime_paths, agent_name, toolkit):
        api_address = get_api_server_address()
        assert api_address is not None
        return AgentCliShellEnv(api_address.base_url, token, _local_bin_dir(runtime_paths))
    primary_url = _worker_primary_url(runtime_paths)
    assert primary_url is not None
    return AgentCliShellEnv(primary_url, token)
