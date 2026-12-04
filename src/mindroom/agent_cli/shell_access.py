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
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.runtime_state import get_api_server_address
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.runtime_context import current_plugins
from mindroom.tool_system.settings import resolve_tool_settings
from mindroom.tools.shell import shell_refuses_commands
from mindroom.workers.backend_kinds import WorkerBackendKind, worker_backend_kind
from mindroom.workers.backends.docker_config import DOCKER_HOST_ALIAS

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["agent_cli_shell_env", "minimal_shell_problems"]

_PRIMARY_URL_ENV = "MINDROOM_AGENT_CLI_PRIMARY_URL"
_GATEWAY_URL_ENV = "MINDROOM_SCRIPT_GATEWAY_URL"


def _shell_runs_in_primary(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    *,
    tools: ToolRegistry | None = None,
) -> bool:
    tools = tools if tools is not None else current_plugins(config, runtime_paths).tools
    return not resolve_agent_tools(config, agent_name, tools).runs_in_worker(
        "shell",
        tool_placement(runtime_paths, tools),
    )


def _ensure_launcher(bin_dir: Path, name: str, script: str) -> None:
    launcher = bin_dir / name
    # -P keeps a checkout in the shell's working directory from shadowing the installed package.
    contents = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -P -c {shlex.quote(script)} "$@"\n'
    if launcher.is_file() and launcher.read_text(encoding="utf-8") == contents and os.access(launcher, os.X_OK):
        return

    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=bin_dir, delete=False) as temp:
            staged = Path(temp.name)
            temp.write(contents)
        staged.chmod(0o700)
        staged.replace(launcher)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _local_bin_dir(runtime_paths: RuntimePaths) -> str:
    """Expose `mindroom-agent` and `apply_patch` without adding MindRoom's whole environment to PATH.

    It lives in MindRoom's own storage rather than shared temp, where another local user
    could recreate the name with their own programs after a temp cleaner removed it.
    """
    bin_dir = runtime_paths.storage_root / "agent_cli_bin"
    _ensure_launcher(
        bin_dir,
        "mindroom-agent",
        "import sys; from mindroom.agent_cli.main import main; sys.exit(main())",
    )
    _ensure_launcher(
        bin_dir,
        "apply_patch",
        "import sys; from mindroom.agent_cli.apply_patch import main; sys.exit(main())",
    )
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


def _worker_primary_endpoint(runtime_paths: RuntimePaths) -> tuple[str | None, bool]:
    """Return the worker-reachable API origin (if known) and whether it is the isolated listener.

    An explicit setting wins. Next comes the origin of an isolated script gateway served
    by this primary's gateway-only listener, which also serves the CLI routes to workers
    kept off the general API. Otherwise the running API's address is used, through the
    Docker host alias when it listens on every interface. Raises ValueError for a
    malformed setting.
    """
    configured = runtime_paths.env_value(_PRIMARY_URL_ENV)
    if (
        runtime_paths.env_flag("MINDROOM_SCRIPT_GATEWAY_ISOLATED")
        and (runtime_paths.env_value("MINDROOM_SCRIPT_GATEWAY_PORT") or "").strip()
    ):
        gateway = urlsplit((runtime_paths.env_value(_GATEWAY_URL_ENV) or "").strip())
        # A path prefix means a proxy in front of the listener, which may not route the CLI routes.
        if gateway.path.rstrip("/") == "/api/script-gateway":
            if not configured:
                return _safe_origin(f"{gateway.scheme}://{gateway.netloc}"), True
            url = _safe_origin(configured)
            origin = urlsplit(url)
            default_port = 443 if origin.scheme == "https" else 80
            return url, (
                origin.scheme == gateway.scheme
                and origin.hostname == gateway.hostname
                and (origin.port if origin.port is not None else default_port)
                == (gateway.port if gateway.port is not None else default_port)
            )
    if configured:
        return _safe_origin(configured), False
    api_address = get_api_server_address()
    if api_address is None or _loopback(api_address.host):
        return None, False
    host = api_address.host
    if host in {"0.0.0.0", "::"}:  # noqa: S104
        if worker_backend_kind(runtime_paths) is not WorkerBackendKind.DOCKER:
            return None, False
        host = DOCKER_HOST_ALIAS
    return _safe_origin(f"http://{f'[{host}]' if ':' in host else host}:{api_address.port}"), False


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
        primary_url, _ = _worker_primary_endpoint(runtime_paths)
    except ValueError:
        problems.append(f"Set `{_PRIMARY_URL_ENV}` to a plain `http(s)://host:port` origin.")
    else:
        if primary_url is None:
            problems.append(
                f"Set `{_PRIMARY_URL_ENV}` to the MindRoom API origin as reached from inside worker shells.",
            )
    return problems


def minimal_shell_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    *,
    worker_target: ResolvedWorkerTarget | None = None,
    require_api_server: bool = True,
    headless_base_url: str | None = None,
    tools: ToolRegistry | None = None,
) -> list[str]:
    """Return what keeps minimal Bash from reaching MindRoom where this agent's shell runs, each phrased as its fix."""
    tools = tools if tools is not None else current_plugins(config, runtime_paths).tools
    runs_in_primary = _shell_runs_in_primary(config, runtime_paths, agent_name, tools=tools)
    if runs_in_primary:
        try:
            for entry in resolve_agent_tools(config, agent_name, tools).candidates():
                if entry.name != "shell":
                    continue
                settings = resolve_tool_settings(
                    "shell",
                    runtime_paths,
                    tools=tools,
                    worker_target=worker_target,
                    tool_config_overrides=entry.tool_config_overrides,
                    allowed_shared_services=(
                        config.get_worker_grantable_credentials()
                        if worker_target is not None and worker_target.worker_scope is not None
                        else None
                    ),
                )
                if settings.values.get("local_sandbox", "off") != "off":
                    return ["Use standard mode: a local OS-sandboxed shell cannot run minimal Bash."]
        except ValueError:
            return [f"Fix the `shell` tool configuration of `{agent_name}` so it loads."]
    # Only this process's API serves the response grants, wherever the shell runs.
    if require_api_server and headless_base_url is None and get_api_server_address() is None:
        return ["Run MindRoom with its API server (without `--no-api`), because the CLI calls back through it."]
    if not runs_in_primary:
        return _worker_problems(runtime_paths)
    if shell_refuses_commands(runtime_paths, allow_without_worker=config.defaults.allow_shell_without_worker):
        return [
            "Route `shell` to a worker or set `defaults.allow_shell_without_worker: true`, "
            "because the shell refuses commands in MindRoom's own process.",
        ]
    return []


def agent_cli_shell_env(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    token: str,
    *,
    headless_base_url: str | None = None,
) -> AgentCliShellEnv:
    """Return the CLI environment once `minimal_shell_problems` found none, using the owning listener's origin."""
    if _shell_runs_in_primary(config, runtime_paths, agent_name):
        base_url = headless_base_url
        if base_url is None:
            api_address = get_api_server_address()
            assert api_address is not None
            base_url = api_address.base_url
        return AgentCliShellEnv(base_url, token, _local_bin_dir(runtime_paths))
    primary_url, gateway_only = _worker_primary_endpoint(runtime_paths)
    assert primary_url is not None
    return AgentCliShellEnv(primary_url, token, gateway_only=gateway_only)
