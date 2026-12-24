"""Minimal Bash runs where the agent's shell runs and calls MindRoom back from there."""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import socket
import stat
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI

from mindroom import ai
from mindroom.agent_cli.session import ScopedAgentCliEndpoint, TurnToolRegistry, scoped_agent_cli_endpoint
from mindroom.agent_cli.shell_access import agent_cli_shell_env, minimal_shell_problems
from mindroom.agent_cli.shell_contract import bound_agent_cli_shell_env
from mindroom.api.agent_cli import bind_agent_cli_registry, router
from mindroom.config.agent import AgentConfig
from mindroom.config.models import ToolConfigEntry
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.runtime_state import clear_api_server_address, set_api_server_address
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.test_agent_cli_authority import _runtime_context, _turn_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from mindroom.constants import RuntimePaths

_COMMAND = (
    # A `mindroom` directory where the agent works, like a checkout, must not replace the installed CLI.
    "mkdir -p checkout/mindroom && echo 'raise SystemExit(9)' > checkout/mindroom/__init__.py && cd checkout && "
    "mindroom-agent tools list && "
    'printf "path=%s\\n" "$PATH" && '
    'printf "pass=%s\\n" "$PASSTHROUGH_PROBE"'
)


@pytest_asyncio.fixture
async def running_api() -> AsyncIterator[TurnToolRegistry]:
    """Serve the real CLI routes like `mindroom run`, on a loopback port the shell can call."""
    registry = TurnToolRegistry()
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", ws="none"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:  # noqa: ASYNC110 - uvicorn exposes startup only as a flag
        await asyncio.sleep(0.01)
    set_api_server_address("127.0.0.1", sock.getsockname()[1])
    try:
        yield registry
    finally:
        clear_api_server_address()
        server.should_exit = True
        await serving
        sock.close()


@pytest.mark.asyncio
async def test_local_minimal_bash_runs_the_real_cli_against_the_running_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,
) -> None:
    """Without workers, the response's Bash finds `mindroom-agent` and reaches the API with its grant."""
    runtime = _runtime_context(tmp_path, cli_registry=running_api)
    # An older `mindroom-agent` on the agent's own PATH, like a `uv tool install`, must not shadow the response's CLI.
    stale_bin = tmp_path / "stale-bin"
    stale_bin.mkdir()
    (stale_bin / "mindroom-agent").write_text("#!/bin/sh\necho stale-mindroom-agent\nexit 7\n")
    (stale_bin / "mindroom-agent").chmod(0o755)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=[
            ToolConfigEntry(
                name="shell",
                overrides={"extra_env_passthrough": ["PASSTHROUGH_PROBE"], "shell_path_prepend": str(stale_bin)},
            ),
            ToolConfigEntry(name="calculator"),
        ],
        memory_backend="file",
    )
    runtime = replace(
        runtime,
        runtime_paths=replace(
            runtime.runtime_paths,
            # Arbitrary process variables reach shells only through the agent's passthrough setting.
            process_env={**runtime.runtime_paths.process_env, "PASSTHROUGH_PROBE": "visible"},
        ),
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [[("bash", {"command": _COMMAND})], "done"]

    # A managed response nested under a headless scope must still reach its own registry and listener.
    with (
        tool_runtime_context(runtime),
        scoped_agent_cli_endpoint(ScopedAgentCliEndpoint(TurnToolRegistry(), "http://127.0.0.1:1")),
    ):
        result = await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                run_id=None,
                prompt="List your tools",
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )

    assert "done" in result.text
    assert offered_tools(provider.requests[0]) == ["bash", "start_goal"]
    output = next(message.get_content_string() for message in provider.requests[1].messages if message.role == "tool")
    assert '"toolkit":"calculator"' in output.replace(" ", ""), output
    # The agent's own shell settings still apply, like in its ordinary local shell.
    assert "pass=visible" in output, output
    # Only the private launchers are added, not MindRoom's whole environment.
    bin_dir = Path(output.split("path=", 1)[1].splitlines()[0].split(os.pathsep)[0])
    assert {path.name for path in bin_dir.iterdir()} == {"mindroom-agent", "apply_patch"}
    # Outside every agent directory that worker code could write.
    assert not bin_dir.is_relative_to(runtime.runtime_paths.storage_root / "agents")
    # The grant dies with the response.
    assert not running_api._owners


@pytest.mark.asyncio
async def test_local_minimal_bash_applies_a_heredoc_in_a_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,
) -> None:
    """The private launcher works even when a workspace could shadow the installed package."""
    runtime = _runtime_context(tmp_path, cli_registry=running_api)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=[ToolConfigEntry(name="shell")],
        memory_backend="file",
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    checkout = tmp_path / "checkout"
    (checkout / "mindroom").mkdir(parents=True)
    (checkout / "mindroom" / "__init__.py").write_text("raise SystemExit(9)\n")
    command = (
        f"cd {shlex.quote(str(checkout))} && apply_patch <<'EOF'\n"
        "*** Begin Patch\n*** Add File: nested/file.txt\n+hello\n*** End Patch\nEOF\n"
    )
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [[("bash", {"command": command})], "done"]

    with tool_runtime_context(runtime):
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                run_id=None,
                prompt="Edit the checkout",
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )

    output = next(message.get_content_string() for message in provider.requests[1].messages if message.role == "tool")
    assert "Success. Updated the following files:\nA nested/file.txt" in output, output
    assert (checkout / "nested" / "file.txt").read_bytes() == b"hello\n"


@pytest.fixture
def api_address() -> Iterator[None]:
    """Run like `mindroom run`, which serves its API on every interface by default."""
    set_api_server_address("0.0.0.0", 8765)  # noqa: S104 - the default bind address
    yield
    clear_api_server_address()


_ISOLATED_GATEWAY = {
    "MINDROOM_SCRIPT_GATEWAY_PORT": "8767",
    "MINDROOM_SCRIPT_GATEWAY_URL": "http://mindroom-script-gateway:8767/api/script-gateway",
    "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "true",
}


def _worker_paths(tmp_path: Path, **env: str) -> RuntimePaths:
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_API_KEY": "dashboard-key", "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test", **env},
    )


@pytest.mark.usefixtures("api_address")
@pytest.mark.parametrize(
    ("env", "expected", "gateway_only"),
    [
        ({"MINDROOM_WORKER_BACKEND": "docker"}, "http://host.docker.internal:8765", False),
        (
            {"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://mindroom:8765/"},
            "http://mindroom:8765",
            False,
        ),
        (
            {"MINDROOM_WORKER_BACKEND": "kubernetes", **_ISOLATED_GATEWAY},
            "http://mindroom-script-gateway:8767",
            True,
        ),
        (
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                **_ISOLATED_GATEWAY,
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://mindroom:8767",
            },
            "http://mindroom:8767",
            False,
        ),
        (
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                **_ISOLATED_GATEWAY,
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://mindroom-script-gateway:8767/",
            },
            "http://mindroom-script-gateway:8767",
            True,
        ),
        (
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                **_ISOLATED_GATEWAY,
                "MINDROOM_SCRIPT_GATEWAY_URL": "https://gateway.example/api/script-gateway",
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "https://gateway.example:443",
            },
            "https://gateway.example:443",
            True,
        ),
        (
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                **_ISOLATED_GATEWAY,
                "MINDROOM_SCRIPT_GATEWAY_PORT": "misconfigured",
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "https://mindroom.example",
            },
            "https://mindroom.example",
            False,
        ),
        (
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                **_ISOLATED_GATEWAY,
                "MINDROOM_SCRIPT_GATEWAY_URL": "https://proxy.example/prefix/api/script-gateway",
                "MINDROOM_AGENT_CLI_PRIMARY_URL": "https://proxy.example",
            },
            "https://proxy.example",
            False,
        ),
    ],
)
def test_worker_shells_call_back_through_the_address_workers_reach(
    tmp_path: Path,
    env: dict[str, str],
    expected: str,
    *,
    gateway_only: bool,
) -> None:
    """The agent's ordinary worker gets the API as the worker reaches it, with no launcher directory."""
    config = _runtime_context(tmp_path).config
    paths = _worker_paths(tmp_path, **env)

    assert minimal_shell_problems(config, paths, "helper") == []
    shell_env = agent_cli_shell_env(config, paths, "helper", "grant")
    assert (shell_env.api_url, shell_env.token) == (expected, "grant")
    assert shell_env.bin_dir is None
    assert shell_env.gateway_only is gateway_only


@pytest.mark.usefixtures("api_address")
def test_primary_shell_keeps_its_general_api_grant_when_a_gateway_is_configured(tmp_path: Path) -> None:
    """The listener used by worker shells must not limit a shell running in the primary."""
    runtime = _runtime_context(tmp_path)
    paths = replace(runtime.runtime_paths, process_env=_ISOLATED_GATEWAY)
    shell_env = agent_cli_shell_env(runtime.config, paths, "helper", "grant")
    assert shell_env.api_url.endswith(":8765")
    assert not shell_env.gateway_only


@pytest.mark.usefixtures("api_address")
def test_worker_shells_without_a_known_address_or_key_list_every_fix(tmp_path: Path) -> None:
    """Only Docker maps a wildcard bind to the host, and worker shells need a protected API."""
    config = _runtime_context(tmp_path).config
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"},
    )

    problems = minimal_shell_problems(config, paths, "helper")

    assert [problem.split("`")[1] for problem in problems] == ["MINDROOM_API_KEY", "MINDROOM_AGENT_CLI_PRIMARY_URL"]


@pytest.mark.usefixtures("api_address")
@pytest.mark.parametrize(
    "gateway",
    [
        {**_ISOLATED_GATEWAY, "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "false"},
        {**_ISOLATED_GATEWAY, "MINDROOM_SCRIPT_GATEWAY_PORT": ""},
        {**_ISOLATED_GATEWAY, "MINDROOM_SCRIPT_GATEWAY_URL": "https://proxy.example/prefix/api/script-gateway"},
    ],
    ids=["not-attested", "no-gateway-listener", "proxy-path-prefix"],
)
def test_worker_shells_use_only_this_primarys_isolated_gateway_listener(
    tmp_path: Path,
    gateway: dict[str, str],
) -> None:
    """A gateway URL that may not reach the gateway-only listener's CLI routes is not used."""
    config = _runtime_context(tmp_path).config
    paths = _worker_paths(tmp_path, MINDROOM_WORKER_BACKEND="kubernetes", **gateway)

    problems = minimal_shell_problems(config, paths, "helper")

    assert [problem.split("`")[1] for problem in problems] == ["MINDROOM_AGENT_CLI_PRIMARY_URL"]


@pytest.mark.usefixtures("api_address", "real_shell_refusal")
@pytest.mark.parametrize("allowed", [False, True])
def test_minimal_bash_without_a_worker_needs_the_shell_allowed_there(tmp_path: Path, *, allowed: bool) -> None:
    """A shell in MindRoom's own process refuses its commands unless `defaults.allow_shell_without_worker` is on."""
    runtime = _runtime_context(tmp_path)
    runtime.config.defaults.allow_shell_without_worker = allowed

    assert minimal_shell_problems(runtime.config, runtime.runtime_paths, "helper") == (
        []
        if allowed
        else [
            "Route `shell` to a worker or set `defaults.allow_shell_without_worker: true`, "
            "because the shell refuses commands in MindRoom's own process.",
        ]
    )


@pytest.mark.parametrize("worker", [False, True], ids=["local", "worker"])
def test_minimal_bash_needs_the_running_api(tmp_path: Path, *, worker: bool) -> None:
    """Only this process's API serves the grants, wherever the shell runs, even with an explicit URL."""
    runtime = _runtime_context(tmp_path)
    paths = (
        _worker_paths(tmp_path, MINDROOM_WORKER_BACKEND="docker", MINDROOM_AGENT_CLI_PRIMARY_URL="http://mindroom:8765")
        if worker
        else runtime.runtime_paths
    )

    assert minimal_shell_problems(runtime.config, paths, "helper") == [
        "Run MindRoom with its API server (without `--no-api`), because the CLI calls back through it.",
    ]


@pytest.mark.usefixtures("api_address")
def test_local_launcher_directory_is_private_to_mindroom(tmp_path: Path) -> None:
    """The directory first on the shell's PATH is in MindRoom's storage, not shared temp another local user could refill."""
    runtime = _runtime_context(tmp_path)
    storage_root = runtime.runtime_paths.storage_root
    first = agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir
    assert first is not None
    bin_dir = Path(first)
    assert bin_dir.parent == storage_root
    assert stat.S_IMODE(bin_dir.stat().st_mode) == 0o700
    # A launcher an earlier installation left there runs that installation's interpreter.
    launcher = bin_dir / "mindroom-agent"
    launcher.write_text("#!/bin/sh\nexec /old/venv/bin/python\n")

    assert agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir == first
    assert "/old/venv" not in launcher.read_text()
    assert os.access(launcher, os.X_OK)


@pytest.mark.asyncio
@pytest.mark.usefixtures("api_address")
async def test_local_launcher_directory_with_a_comma_stays_on_path(tmp_path: Path) -> None:
    """A comma in the storage path does not split the launcher directory into separate PATH entries."""
    runtime = _runtime_context(tmp_path / "Smith, John")
    shell_env = agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant")
    shell = get_tool_by_name(
        "shell",
        runtime.runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    run = shell.functions["run_shell_command"]

    with bound_agent_cli_shell_env(shell_env, window="bash"):
        output = await run("command -v mindroom-agent")

    assert output.strip() == f"{shell_env.bin_dir}/mindroom-agent"


@pytest.mark.usefixtures("api_address")
def test_local_launcher_is_recreated_after_removal(tmp_path: Path) -> None:
    """A long-running MindRoom makes the launcher again after something removes it."""
    runtime = _runtime_context(tmp_path)
    first = agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir
    assert first is not None
    shutil.rmtree(first)

    second = agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir

    assert second is not None
    assert os.access(Path(second) / "mindroom-agent", os.X_OK)


@pytest.mark.usefixtures("api_address")
def test_local_launcher_is_made_executable_again(tmp_path: Path) -> None:
    """A launcher with the right content that lost its exec bit would fail every minimal command."""
    runtime = _runtime_context(tmp_path)
    first = agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir
    assert first is not None
    launcher = Path(first) / "mindroom-agent"
    launcher.chmod(0o644)

    assert agent_cli_shell_env(runtime.config, runtime.runtime_paths, "helper", "grant").bin_dir == first
    assert os.access(launcher, os.X_OK)
