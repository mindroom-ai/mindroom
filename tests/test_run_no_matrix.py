"""Exercise the API-only lifecycle with a real CLI process and no homeserver."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
from typer.testing import CliRunner

from mindroom.cli.main import app
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.state import matrix_state_for_runtime, update_matrix_state
from tests.support.plugins import GENERATION_PROBE_TOOL

if TYPE_CHECKING:
    from collections.abc import Callable

# The model is the only stand-in. An audit hook records even a connection failure the runtime catches.
_RUN = r"""
import json
import sys
from dataclasses import replace
from pathlib import Path
from pytest import MonkeyPatch
from mindroom.agents import create_agent
from mindroom.tool_jobs.execution_authority import JobCall, authorized_tool_call, check_current_execution_authority
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.context_scope import get_detached_requester_context
from mindroom.tool_system.invocation import ToolCallContext
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import current_execution_identity
from mindroom.turn_model import TurnModel
from mindroom.workers.models import WorkerSandboxConfig
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.support.plugins import write_generation_probe_plugin
from tests.support.turn_mocks import install_model_providers

matrix_port = int(sys.argv.pop(1))
def audit(event, args):
    if event == 'socket.connect' and args[1] == ('127.0.0.1', matrix_port):
        Path('matrix-attempt').touch()
sys.addaudithook(audit)
plugin = Path('plugins/echo')
write_generation_probe_plugin(plugin, 1)
manifest = plugin / 'mindroom.plugin.json'
manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'lifecycle_module': 'lifecycle.py'}))
(plugin / 'lifecycle.py').write_text(
    "from contextlib import asynccontextmanager\nfrom pathlib import Path\n"
    "@asynccontextmanager\nasync def lifespan(lifecycle):\n"
    "    Path('plugin-started').touch()\n    yield\n    Path('plugin-stopped').touch()\n"
)
with (plugin / 'hooks.py').open('a') as hooks:
    hooks.write(
        "\nfrom pathlib import Path\n"
        "from mindroom.hooks.decorators import hook\n"
        "from mindroom.hooks.types import EVENT_CONFIG_RELOADED\n"
        "@hook(EVENT_CONFIG_RELOADED)\n"
        "async def reloaded(ctx):\n"
        "    Path('config-reloaded').write_text(','.join((*ctx.added_entities, *ctx.removed_entities)))\n"
    )

async def check_sandbox_grant():
    authority = get_detached_requester_context()
    parent = current_execution_identity()
    assert authority is not None and parent is not None
    paths, config = authority.runtime_paths, authority.config
    child = replace(parent, agent_name='worker', transport_agent_name=parent.agent_name)
    build = create_agent(
        'worker', config, paths, child, knowledge=None, provider=model,
        model=TurnModel('default', 'default', None, False), plugins=config_plugins(config, paths),
        delegation_depth=1, worker_sandbox=WorkerSandboxConfig(),
    )
    assert get_background_runtime(paths) is None
    tool = build.tool_jobs.tools['run_shell_command']
    assert tool.sandboxed
    call = JobCall(tool=tool, arguments={'args': 'true'}, team=False, context=ToolCallContext(
        run_id='sandbox-check', session_id=child.session_id, user_id=child.requester_id,
    ))
    with authorized_tool_call(child, call):
        check_current_execution_authority()

async def tool_results():
    results = {message.tool_call_id: str(message.content) for message in model.requests[-1].messages
               if message.role == 'tool'}
    assert '1' in results['plugin']
    assert 'mcp:hello' in results['mcp']

model = ScriptedModel([
    [Await(check_sandbox_grant), *calls(tool_call('which_generation', 'plugin'), tool_call('echo_echo', 'mcp', text='hello'))],
    [Await(tool_results), *answer('Tools worked.')],
    answer('New agent.'),
])
install_model_providers(MonkeyPatch(), {'default': model})
from mindroom.cli.main import app
app()
"""


def _until(process: subprocess.Popen, log: Path, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        assert process.poll() is None, log.read_text()
        try:
            if condition():
                return
        except httpx.TransportError:
            pass
        time.sleep(0.05)
    pytest.fail(f"API condition did not become true:\n{log.read_text()}")


@pytest.mark.timeout(160)
def test_no_matrix_serves_tools_reloads_and_stops(tmp_path: Path) -> None:  # noqa: PLR0915 - one CLI lifecycle
    """Readiness, two real tools, a watched edit, and SIGTERM need no Matrix connection."""
    mcp_script = tmp_path / "echo.py"
    mcp_script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "server = MCPServer('Echo')\n"
        "@server.tool()\n"
        "def echo(text: str) -> str:\n"
        "    return f'mcp:{text}'\n"
        "server.run()\n",
    )
    config = tmp_path / "config.yaml"
    settings = {
        "administrators": ["@operator:localhost"],
        "models": {"default": {"provider": "openai", "id": "scripted"}},
        "memory": {"backend": "none"},
        "plugins": ["./plugins/echo"],
        "mcp_servers": {"echo": {"transport": "stdio", "command": sys.executable, "args": [str(mcp_script)]}},
        "background_tool_jobs": {"enabled": True},
    }
    agent = {"display_name": "Echo", "tools": [GENERATION_PROBE_TOOL, "mcp_echo"], "include_default_tools": False}
    worker = {"display_name": "Worker", "worker_scope": "user_agent", "tools": ["shell"], "worker_tools": ["shell"]}
    settings["agents"] = {"old": agent, "worker": worker}
    config.write_text(json.dumps(settings))
    log = tmp_path / "run.log"
    checkout = Path(__file__).resolve().parents[1]
    with socket.socket() as homeserver, socket.socket() as api_socket, log.open("w") as output:
        homeserver.bind(("127.0.0.1", 0))  # Reserve a closed port so another service cannot claim it.
        api_socket.bind(("127.0.0.1", 0))
        matrix_port, api_port = homeserver.getsockname()[1], api_socket.getsockname()[1]
        api_socket.close()
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _RUN,
                str(matrix_port),
                "run",
                "--no-matrix",
                "--api-host",
                "127.0.0.1",
                "--api-port",
                str(api_port),
                "--config",
                str(config),
                "--storage-path",
                str(tmp_path / "storage"),
            ],
            cwd=tmp_path,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(tmp_path),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": os.pathsep.join((str(checkout / "src"), str(checkout))),
                "MATRIX_HOMESERVER": f"http://127.0.0.1:{matrix_port}",
                "MINDROOM_PROVISIONING_URL": f"http://127.0.0.1:{matrix_port}",
                "MINDROOM_LOCAL_CLIENT_ID": "paired-id",
                "MINDROOM_LOCAL_CLIENT_SECRET": "paired-secret",
                "MINDROOM_AUTO_BUILD_FRONTEND": "0",
                "OPENAI_API_KEY": "unused",
                "OPENAI_COMPAT_API_KEYS": "test-key",
                "OPENAI_COMPAT_API_KEY_REQUESTERS": '{"test-key":"@operator:localhost"}',
                "MINDROOM_API_KEY": "test-key",
            },
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{api_port}",
                headers={"Authorization": "Bearer test-key"},
            ) as client:

                def complete(name: str) -> httpx.Response:
                    return client.post(
                        "/v1/chat/completions",
                        json={"model": name, "messages": [{"role": "user", "content": "Go"}]},
                    )

                _until(process, log, lambda: client.get("/api/ready").status_code == 200)
                assert client.get("/api/health").status_code == 200
                assert (tmp_path / "plugin-started").exists()
                initial_receipt = client.get("/api/config/reload-status").json()
                initial = complete("old")
                assert initial.status_code == 200, initial.text
                assert initial.json()["choices"][0]["message"]["content"] == "Tools worked."

                settings["agents"] = {"new": agent, "worker": worker}
                edited = config.with_suffix(".new")
                edited.write_text(json.dumps(settings))
                edited.replace(config)
                _until(
                    process,
                    log,
                    lambda: (
                        (receipt := client.get("/api/config/reload-status").json())["status"] == "applied"
                        and receipt["fingerprint"] != initial_receipt["fingerprint"]
                    ),
                )
                assert (tmp_path / "config-reloaded").read_text() == "new,old"
                assert complete("old").status_code == 404
                reloaded = complete("new")
                assert reloaded.status_code == 200, reloaded.text
                assert reloaded.json()["choices"][0]["message"]["content"] == "New agent."

            process.terminate()
            assert process.wait(timeout=20) == 0, log.read_text()
        except Exception:
            print(log.read_text())
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)

    assert (tmp_path / "plugin-stopped").exists()
    assert not (tmp_path / "matrix-attempt").exists(), log.read_text()
    paths = resolve_runtime_paths(config_path=config, storage_path=tmp_path / "storage", process_env={})
    accounts = matrix_state_for_runtime(paths).accounts.values()
    assert {account.username for account in accounts} >= {"mindroom_old", "mindroom_new"}
    assert not any(account.password or account.access_token for account in accounts)


@pytest.mark.parametrize("option", ["--no-api", "--service"])
def test_no_matrix_requires_api_and_foreground(option: str) -> None:
    """Reject incompatible options before attempting startup."""
    result = CliRunner().invoke(app, ["run", "--no-matrix", option])
    assert result.exit_code == 2
    assert f"--no-matrix cannot be combined with {option}" in result.output


def test_no_matrix_refuses_real_matrix_accounts(tmp_path: Path) -> None:
    """A Matrix deployment's storage cannot become an API-only installation."""
    config = tmp_path / "config.yaml"
    config.write_text("agents: {}\n")
    paths = resolve_runtime_paths(config_path=config, storage_path=tmp_path / "storage", process_env={})
    update_matrix_state(paths, lambda state: state.add_account("agent:echo", "echo", "password"))
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--no-matrix",
            "--api-host",
            "127.0.0.1",
            "--config",
            str(config),
            "--storage-path",
            str(paths.storage_root),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "holds a MindRoom instance's Matrix accounts" in result.output


_RESTARTABLE_RUN = """
import asyncio
from pathlib import Path
from pytest import MonkeyPatch
from mindroom.api.app_state import app_state
from mindroom.api.main import app as api_app
from mindroom.cli.main import app
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.support.turn_mocks import install_model_providers

entered = Path('model-entered')
async def hold():
    entered.touch()
    try:
        await asyncio.Event().wait()
    finally:
        if app_state(api_app).embedded is not None:
            Path('cancelled-before-unbind').touch()

model = ScriptedModel([answer('Completed after restart.') if entered.exists() else [Await(hold)]])
install_model_providers(MonkeyPatch(), {'default': model})
app()
"""


@pytest.mark.timeout(220)
def test_sigterm_hands_an_active_api_only_run_to_the_next_server(tmp_path: Path) -> None:
    """The running turn is cancelled before API unbind and taken over with the same run ID."""
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "agents": {"general": {"display_name": "General"}},
                "models": {"default": {"provider": "openai", "id": "scripted"}},
                "memory": {"backend": "none"},
            },
        ),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    checkout = Path(__file__).resolve().parents[1]
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join((str(checkout / "src"), str(checkout))),
        "MINDROOM_AUTO_BUILD_FRONTEND": "0",
        "OPENAI_API_KEY": "unused",
        "OPENAI_COMPAT_API_KEYS": "test-key",
    }
    command = [
        sys.executable,
        "-c",
        _RESTARTABLE_RUN,
        "run",
        "--no-matrix",
        "--api-host",
        "127.0.0.1",
        "--api-port",
        str(port),
        "--config",
        str(config),
        "--storage-path",
        str(tmp_path / "storage"),
    ]
    log = tmp_path / "restart.log"
    headers = {"Authorization": "Bearer test-key", "Idempotency-Key": "restart"}
    with log.open("w") as output, httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=headers) as client:
        run_id = ""
        for restarted in (False, True):
            with subprocess.Popen(command, cwd=tmp_path, env=env, stdout=output, stderr=subprocess.STDOUT) as process:
                try:
                    _until(process, log, lambda: client.get("/api/ready").status_code == 200)
                    if restarted:
                        path = f"/v1/runs/{run_id}"
                        _until(process, log, lambda path=path: client.get(path).json().get("state") == "completed")
                        row = client.get(path).json()
                        assert row["output"] == "Completed after restart."
                        assert row["restarts"] == 1
                    else:

                        def submitted() -> bool:
                            nonlocal run_id
                            response = client.post("/v1/runs", json={"agent": "general", "input": "Start"})
                            if response.status_code not in {200, 202}:
                                return False
                            run_id = response.json()["id"]
                            return True

                        _until(process, log, submitted)
                        _until(process, log, (tmp_path / "model-entered").exists)
                    process.terminate()
                    assert process.wait(timeout=25) == 0, log.read_text()
                    assert (tmp_path / "cancelled-before-unbind").exists()
                finally:
                    if process.poll() is None:
                        process.kill()
