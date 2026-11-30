"""`tool:environment` hooks give one tool call's shell commands their variables, locally and in a worker."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import socket
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom import secret_requests
from mindroom.agent_cli.shell_contract import AgentCliShellEnv, bound_agent_cli_shell_env
from mindroom.api import sandbox_runner
from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import resolve_primary_runtime_paths, resolve_runtime_paths
from mindroom.credentials.manager import CredentialsManager
from mindroom.egress_broker import service as egress_service
from mindroom.egress_broker.secrets import save_secret
from mindroom.egress_broker.service import serve_egress_broker
from mindroom.hooks import (
    BUILTIN_EVENT_NAMES,
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TOOL_RESULT_TRANSFORM,
    HookRegistry,
    ToolAfterCallContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
    ToolResultTransformContext,
    default_timeout_ms_for_event,
    hook,
)
from mindroom.redaction import REDACTED
from mindroom.secret_requests import _TemporarySecrets, secret_holder
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.invocation import ToolCallContext, client_tool_result, execute_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.progress import report_tool_progress, structured_tool_result, tool_progress_reporter
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import detached_tool_scope, tool_runtime_context
from mindroom.tool_system.tool_environment import ToolEnvironment, current_tool_environment
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import resolve_worker_target
from mindroom.workers.backends import local as local_workers
from mindroom.workers.backends.dedicated_launch import DedicatedWorkerLayout, dedicated_worker_startup_runtime_paths
from mindroom.workers.models import WorkerHandle
from mindroom.workers.protocol import CallEnvironment
from tests.agent_tool_helpers import detached_policy
from tests.api.sandbox_runner_support import execute_call
from tests.api.test_sandbox_runner_api import SANDBOX_TOKEN, _write_general_agent_config
from tests.conftest import publish_test_plugins, runtime_paths_for
from tests.test_plugins import _bind_runtime_paths
from tests.test_sandbox_proxy import (
    _MIND_EXECUTION_IDENTITY,
    _forward_proxy_to_seeded_runner,
    _live_primary_config,
    _mind_tool_runtime_context,
    _worker_target,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.tool_system.invocation import ToolCall, ToolMiddleware, ToolNext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_ALICE = _MIND_EXECUTION_IDENTITY
_BOB = replace(_MIND_EXECUTION_IDENTITY, requester_id="@bob:example.org", session_id="session-2")
# MindRoom's own variables: the shell tool passes PLUGIN_SECRET by configuration, the others only when asked, and
# never the control variables, which no command may get.
_CONTROL_NAMES = ("MINDROOM_CREDENTIALS_ENCRYPTION_KEY", "MINDROOM_SANDBOX_PROXY_TOKEN")
# A well-formed key, since the runtime refuses to start with a malformed one.
_ENCRYPTION_KEY = "cHJpbWFyeS1jcmVkZW50aWFscy1rZXktMzItYnl0ZXM="
_PROCESS_ENV = {
    "PLUGIN_SECRET": "primary-secret",
    "PLUGIN_SHARED_KEY": "primary-shared",
    "DATABASE_URL": "postgres://primary",
    "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": _ENCRYPTION_KEY,
    "MINDROOM_SANDBOX_PROXY_TOKEN": "primary-proxy-token",
}
_PRINT_PLUGIN_ENV = 'printf "%s|%s|%s" "$PLUGIN_VALUE" "$PLUGIN_SECRET" "$PLUGIN_SHARED_KEY"'
_PRINT_GRANT_ENV = (
    'printf "%s|%s|%s|%s" "$MINDROOM_AGENT_CLI_URL" "$MINDROOM_AGENT_CLI_TOKEN" "$MINDROOM_AGENT_CLI_WINDOW" '
    '"$PLUGIN_VALUE"'
)


@hook(EVENT_TOOL_ENVIRONMENT)
async def _shell_environment(ctx: ToolEnvironmentContext) -> None:
    if ctx.registered_toolkit == "shell" and ctx.function_name == "run_shell_command":
        ctx.set_env("PLUGIN_VALUE", f"for {ctx.requester_id}")
        # The removal wins over the pass-through that also matches it.
        ctx.unset_env("PLUGIN_SECRET")
        ctx.pass_through("PLUGIN_*")


def _registry(*callbacks: object) -> HookRegistry:
    plugin = SimpleNamespace(
        name="environment-plugin",
        discovered_hooks=callbacks,
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./plugins/environment-plugin"),
        plugin_order=0,
    )
    return HookRegistry.from_plugins([plugin])


@dataclass
class _Shell:
    """The shell tool's command function, built to run in the primary or in a worker."""

    function: ToolFunction
    # The worker requests the calls sent; always empty for a local shell.
    sent: list[dict[str, Any]]
    runtime: Callable[[], AbstractContextManager[object]]
    # The agent workspace a worker command runs in; None for a local shell.
    workspace: Path | None = None

    async def call(
        self,
        registry: HookRegistry,
        arguments: dict[str, Any],
        *,
        identity: ToolExecutionIdentity = _ALICE,
        function: ToolFunction | None = None,
        policy: ToolMiddleware | None = None,
    ) -> ToolOutcome:
        """Run one tool call with ``arguments`` through ``policy``, by default the tool-call policy of ``registry``."""
        policy = policy or detached_policy(registry)
        with self.runtime(), detached_tool_scope(identity):
            return await execute_tool_call(
                function or self.function,
                arguments,
                ToolCallContext(run_id=f"run-{identity.requester_id}", session_id=identity.session_id, user_id=None),
                middleware=(policy,),
            )

    async def run(self, registry: HookRegistry, command: str, **call: Any) -> str:  # noqa: ANN401
        """Run ``command`` as one shell call and return the line it printed."""
        outcome = await self.call(registry, {"args": ["bash", "-c", command]}, **call)
        assert not outcome.is_error, outcome.content
        return outcome.content.rsplit("\n", 1)[-1]


def _function(toolkit: object, key: str, name: str) -> ToolFunction:
    return next(function for function in adapt_toolkit(toolkit, key=key).functions if function.name == name)


def _local_shell(tmp_path: Path, **shell_settings: str) -> _Shell:
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env=_PROCESS_ENV,
    )
    toolkit = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        tool_config_overrides={"extra_env_passthrough": "PLUGIN_SECRET", **shell_settings},
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    return _Shell(_function(toolkit, "shell", "run_shell_command"), sent=[], runtime=nullcontext)


def _worker_tool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tool_name: str,
    function_name: str,
    **shell_settings: str,
) -> _Shell:
    for name, value in _PROCESS_ENV.items():
        monkeypatch.setenv(name, value)
    primary_paths, workspace, sent = _forward_proxy_to_seeded_runner(
        monkeypatch,
        tmp_path,
        proxy_tools=frozenset({tool_name}),
    )
    live_config = _live_primary_config(primary_paths)
    workspace.mkdir(parents=True)
    toolkit = get_tool_by_name(
        tool_name,
        primary_paths,
        runtime_config=live_config,
        tool_config_overrides=(
            {"extra_env_passthrough": "PLUGIN_SECRET", **shell_settings} if tool_name == "shell" else None
        ),
        tool_init_overrides={"base_dir": str(workspace)},
        worker_target=_worker_target(primary_paths, None, "mind", _MIND_EXECUTION_IDENTITY),
        tools=builtin_tool_registry(),
    )
    return _Shell(
        _function(toolkit, tool_name, function_name),
        sent=sent,
        runtime=lambda: tool_runtime_context(_mind_tool_runtime_context(primary_paths, live_config)),
        workspace=workspace,
    )


@pytest.fixture(params=["local", "worker"])
def make_shell(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Callable[..., _Shell]:
    """Build the shell tool, with any shell tool settings, to run commands in the primary process or in a worker."""
    if request.param == "local":
        return functools.partial(_local_shell, tmp_path)
    return functools.partial(_worker_tool, monkeypatch, tmp_path, "shell", "run_shell_command")


@pytest.fixture
def shell(make_shell: Callable[..., _Shell]) -> _Shell:
    """The shell tool running commands in the primary process or in a worker."""
    return make_shell()


def test_tool_environment_is_a_builtin_collector_event() -> None:
    """Plugins register for it like any built-in event, with the tool hooks' short default timeout."""
    assert EVENT_TOOL_ENVIRONMENT in BUILTIN_EVENT_NAMES
    assert default_timeout_ms_for_event(EVENT_TOOL_ENVIRONMENT) == 200


@pytest.mark.asyncio
async def test_a_hook_s_variables_reach_the_call_s_command_wherever_it_runs(shell: _Shell) -> None:
    """One collector sets, removes, and passes through variables for the command the same call runs."""
    without_hooks = await shell.run(HookRegistry.empty(), _PRINT_PLUGIN_ENV)
    with_hook = await shell.run(_registry(_shell_environment), _PRINT_PLUGIN_ENV)

    assert without_hooks == "|primary-secret|"
    assert with_hook == "for @alice:example.org||primary-shared"
    if shell.sent:
        execution_env = shell.sent[-1]["execution_env"]
        assert execution_env["PLUGIN_VALUE"] == "for @alice:example.org"
        assert execution_env["PLUGIN_SHARED_KEY"] == "primary-shared"
        assert "PLUGIN_SECRET" not in execution_env


@pytest.mark.asyncio
async def test_a_removal_also_keeps_an_inherited_variable_from_the_command(
    shell: _Shell,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A variable the command would inherit, such as the proxy MindRoom or the worker runs with, stays removed."""
    monkeypatch.setenv("HTTPS_PROXY", "http://operator-proxy:3128")

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def connect_directly(ctx: ToolEnvironmentContext) -> None:
        ctx.unset_env("HTTPS_PROXY")

    command = 'printf "%s" "${HTTPS_PROXY-unset}"'
    inherited = await shell.run(HookRegistry.empty(), command)
    removed = await shell.run(_registry(connect_directly), command)

    assert (inherited, removed) == ("http://operator-proxy:3128", "unset")
    if shell.sent:
        assert shell.sent[-1]["environment"]["unset_names"] == ["HTTPS_PROXY"]


@pytest.mark.parametrize("pattern", ["MINDROOM_*", "*"])
@pytest.mark.asyncio
async def test_pass_through_never_hands_a_command_mindroom_s_control_variables(shell: _Shell, pattern: str) -> None:
    """Even a pass-through matching every variable keeps the encryption key and sandbox token from the command."""

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def everything(ctx: ToolEnvironmentContext) -> None:
        ctx.pass_through(pattern)

    command = 'printf "%s|%s|%s" "${MINDROOM_CREDENTIALS_ENCRYPTION_KEY-unset}" "${MINDROOM_SANDBOX_PROXY_TOKEN-unset}" "${PLUGIN_SHARED_KEY-unset}"'

    assert (
        await shell.run(_registry(everything), command)
        == f"unset|unset|{'primary-shared' if pattern == '*' else 'unset'}"
    )
    if shell.sent:
        request = shell.sent[-1]
        assert set(_CONTROL_NAMES).isdisjoint(request["execution_env"])
        assert _ENCRYPTION_KEY not in json.dumps(request)


@pytest.mark.asyncio
async def test_a_hook_s_values_win_over_the_workspace_script_of_a_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A value or removal a hook makes holds even where the workspace's `.mindroom/worker-env.sh` exports the name."""
    shell = _worker_tool(monkeypatch, tmp_path, "shell", "run_shell_command")
    assert shell.workspace is not None
    script = shell.workspace / ".mindroom" / "worker-env.sh"
    script.parent.mkdir()
    script.write_text(
        "export GITHUB_TOKEN=from-script PLUGIN_SECRET=from-script PLUGIN_SCRIPT_ONLY=from-script\n",
        encoding="utf-8",
    )

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def fresh_token(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("GITHUB_TOKEN", "from-hook")
        ctx.unset_env("PLUGIN_SECRET")

    command = 'printf "%s|%s|%s" "${GITHUB_TOKEN-unset}" "${PLUGIN_SECRET-unset}" "${PLUGIN_SCRIPT_ONLY-unset}"'
    script_only = await shell.run(HookRegistry.empty(), command)
    with_hook = await shell.run(_registry(fresh_token), command)

    assert script_only == "from-script|from-script|from-script"
    assert with_hook == "from-hook|unset|from-script"
    assert shell.sent[-1]["environment"]["set_names"] == ["GITHUB_TOKEN"]


@pytest.mark.asyncio
async def test_database_url_variables_reach_the_command_wherever_it_runs(shell: _Shell) -> None:
    """Names a worker otherwise keeps from its commands, such as database URLs, reach one a hook gives them to."""

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def database(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("APP_DATABASE_URL", "postgres://app")
        ctx.pass_through("DATABASE_URL")

    output = await shell.run(_registry(database), 'printf "%s|%s" "${APP_DATABASE_URL-unset}" "${DATABASE_URL-unset}"')

    assert output == "postgres://app|postgres://primary"


def _broker_sets_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox_proxy, "egress_broker_enabled", lambda _runtime_paths: True)
    monkeypatch.setattr(sandbox_proxy, "egress_agent_scope", lambda _config, agent_name, _runtime_paths: agent_name)
    monkeypatch.setattr(egress_service, "execution_env_for_worker", lambda *_args, **_kwargs: {"HTTPS_PROXY": "egress"})


def _remove_the_proxy(ctx: ToolEnvironmentContext) -> None:
    ctx.unset_env("HTTPS_PROXY")


def _set_the_proxy(ctx: ToolEnvironmentContext) -> None:
    ctx.set_env("HTTPS_PROXY", "from-hook")


@pytest.mark.parametrize("change", [_remove_the_proxy, _set_the_proxy], ids=["removed", "set"])
@pytest.mark.asyncio
async def test_the_egress_proxy_a_worker_call_gets_wins_over_a_hook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: Callable[[ToolEnvironmentContext], None],
) -> None:
    """The egress broker's proxy for the call applies over a hook's change."""
    shell = _worker_tool(monkeypatch, tmp_path, "shell", "run_shell_command")
    _broker_sets_the_proxy(monkeypatch)

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def proxy(ctx: ToolEnvironmentContext) -> None:
        change(ctx)

    assert await shell.run(_registry(proxy), 'printf "%s" "${HTTPS_PROXY-unset}"') == "egress"


async def _run_in_agent_keys_primary_shell(
    tmp_path: Path,
    command: str,
    process_env: dict[str, str] | None = None,
    **shell_settings: str,
) -> tuple[str, int]:
    """Run `command` in the primary shell of an Agent Keys agent with a running broker; return its line and port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_EGRESS_BROKER_PORT": str(port),
            "MINDROOM_EGRESS_BROKER_HOST": "127.0.0.1",
            "MINDROOM_EGRESS_BROKER_URL": f"http://host.docker.internal:{port}",
            **(process_env or {}),
        },
    )
    config = Config(
        agents={
            "mind": {"display_name": "Mind", "tools": ["shell", "egress_credentials"], "include_default_tools": False},
        },
        egress_broker={
            "services": {
                "github": {
                    "rules": [{"host": "api.github.com", "auth": {"type": "bearer"}}],
                    "placeholder_env": {"GH_TOKEN": "mindroom-brokered"},
                },
            },
        },
    )
    manager = CredentialsManager(runtime_paths.storage_root / "credentials")
    save_secret(manager, resolve_worker_target(None, "mind", _ALICE), "github", "s3cret")
    toolkit = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        tool_config_overrides=shell_settings or None,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    shell = _Shell(_function(toolkit, "shell", "run_shell_command"), sent=[], runtime=nullcontext)
    async with serve_egress_broker(runtime_paths, config_provider=lambda: config, credentials_manager=manager):
        outcome = await shell.call(
            HookRegistry.empty(),
            {"args": ["bash", "-c", command]},
            policy=detached_policy(HookRegistry.empty(), config=config, runtime_paths=runtime_paths),
        )
    assert not outcome.is_error, outcome.content
    return outcome.content.rsplit("\n", 1)[-1], port


@pytest.mark.asyncio
async def test_a_primary_shell_command_of_an_agent_keys_agent_gets_the_broker_env(tmp_path: Path) -> None:
    """A shell that runs in the primary reaches the broker on loopback and trusts it through files, like a worker does.

    The worker-facing URL is not used, since it may not resolve on the primary's host, and the CA PEM stays out.
    """
    command = (
        'printf "%s|%s|%s|%s" "${HTTPS_PROXY##*@}" "${GH_TOKEN-unset}" '
        '"$(test -s "$SSL_CERT_FILE" && test -s "$NODE_EXTRA_CA_CERTS" && echo files)" '
        '"${MINDROOM_EGRESS_BROKER_CA_PEM-unset}"'
    )

    line, port = await _run_in_agent_keys_primary_shell(tmp_path, command)

    assert line == f"127.0.0.1:{port}|mindroom-brokered|files|unset"


@pytest.mark.asyncio
async def test_the_broker_s_git_config_goes_after_the_git_config_the_shell_settings_pass(tmp_path: Path) -> None:
    """Git config the shell's `extra_env_passthrough` hands a primary command survives the broker's own entries."""
    git_config = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.sshCommand", "GIT_CONFIG_VALUE_0": "ssh -i key"}
    command = (
        'printf "%s|%s|%s|%s|%s" "$GIT_CONFIG_COUNT" "$GIT_CONFIG_KEY_0" "$GIT_CONFIG_VALUE_0" '
        '"$GIT_CONFIG_KEY_1" "$GIT_CONFIG_KEY_2"'
    )

    line, _port = await _run_in_agent_keys_primary_shell(
        tmp_path,
        command,
        git_config,
        extra_env_passthrough="GIT_CONFIG_*",
    )

    assert line == "3|core.sshCommand|ssh -i key|http.proxy|http.proxyAuthMethod"


@pytest.mark.asyncio
async def test_a_removal_leaves_the_workspace_variables_of_a_worker_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A worker command keeps the workspace as its home even when a hook removes the workspace variables."""
    shell = _worker_tool(monkeypatch, tmp_path, "shell", "run_shell_command")

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def remove_home(ctx: ToolEnvironmentContext) -> None:
        ctx.unset_env("HOME")
        ctx.unset_env("MINDROOM_AGENT_WORKSPACE")

    command = 'printf "%s|%s" "${HOME-unset}" "${MINDROOM_AGENT_WORKSPACE-unset}"'
    workspace = await shell.run(HookRegistry.empty(), command)

    assert await shell.run(_registry(remove_home), command) == workspace
    assert "unset" not in workspace


@pytest.mark.asyncio
async def test_a_hook_s_path_keeps_the_entries_a_dedicated_worker_adds(tmp_path: Path) -> None:
    """A dedicated worker still puts its virtualenv first on a command's `PATH` when a hook sets `PATH`.

    The hook's `PATH` also wins over the one the workspace's `.mindroom/worker-env.sh` exports, and only a directory a
    hook prepends comes before the virtualenv.
    """
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    worker_key = "v1:default:unscoped:code"
    primary_runtime = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    worker_runtime = dedicated_worker_startup_runtime_paths(
        DedicatedWorkerLayout(dedicated_root=str(tmp_path / "worker"), config_path=str(config_path), worker_port=8766),
        worker_key=worker_key,
        process_env=primary_runtime.process_env,
        env_file_values=primary_runtime.env_file_values,
    )
    worker_paths = local_workers.local_worker_state_paths_for_root(tmp_path / "worker-root")
    venv_tool = worker_paths.venv_dir / "bin" / "worker-venv-tool"
    venv_tool.parent.mkdir(parents=True)
    venv_tool.write_text("#!/bin/sh\necho from-venv\n", encoding="utf-8")
    venv_tool.chmod(0o755)
    workspace = tmp_path / "workspace"
    (workspace / ".mindroom").mkdir(parents=True)
    (workspace / ".mindroom" / "worker-env.sh").write_text('export PATH="/script/bin:$PATH"\n', encoding="utf-8")
    handle = WorkerHandle(
        worker_id="worker-1",
        worker_key=worker_key,
        endpoint="http://127.0.0.1:8766",
        auth_token=SANDBOX_TOKEN,
        status="ready",
        backend_name="docker",
        last_used_at=0.0,
        created_at=0.0,
    )
    hook_path = os.pathsep.join(("/plugin/bin", os.environ["PATH"]))
    prepared = sandbox_runner._prepare_execute_request(
        execute_call(
            worker_runtime,
            prepared_worker=sandbox_runner.sandbox_worker_prep.PreparedWorkerRequest(
                handle=handle,
                paths=worker_paths,
                base_dir=workspace,
            ),
            tool_name="shell",
            function_name="run_shell_command",
            worker_key=worker_key,
            args=[["bash", "-c", 'printf "%s\\n" "$PATH"; worker-venv-tool']],
            execution_env={"PATH": hook_path},
            environment=CallEnvironment(set_names=["PATH"], path_prepend=["/plugin/wrapper"]),
        ),
    )

    response = await sandbox_runner._execute_prepared_request_inprocess(
        prepared.request,
        prepared.runtime_paths,
        Config(),
        builtin_tool_registry(),
    )

    assert response.ok, response.error
    command_path, tool_output = str(response.result).splitlines()[-2:]
    assert command_path.split(os.pathsep)[:3] == ["/plugin/wrapper", str(venv_tool.parent), "/plugin/bin"]
    assert "/script/bin" not in command_path
    assert tool_output == "from-venv"


def _executable(directory: Path, name: str, output: str) -> Path:
    """Write an executable ``name`` into ``directory`` that prints ``output``, and return the directory."""
    directory.mkdir(parents=True)
    executable = directory / name
    executable.write_text(f"#!/bin/sh\necho {output}\n", encoding="utf-8")
    executable.chmod(0o755)
    return directory


@pytest.mark.asyncio
async def test_a_hook_s_path_directory_comes_before_the_shell_tool_s_own(
    make_shell: Callable[..., _Shell],
    tmp_path: Path,
) -> None:
    """A directory a hook prepends wins over the shell tool's `shell_path_prepend`, so the command finds its wrapper."""
    configured = _executable(tmp_path / "configured-bin", "gh", "configured")
    wrapper = _executable(tmp_path / "plugin-bin", "gh", "plugin-wrapper")
    shell = make_shell(shell_path_prepend=str(configured))

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def wrapper_first(ctx: ToolEnvironmentContext) -> None:
        ctx.prepend_path(str(wrapper))

    command = 'printf "%s|%s" "$(gh)" "$PATH"'
    without_hook = (await shell.run(HookRegistry.empty(), command)).split("|")
    with_hook = (await shell.run(_registry(wrapper_first), command)).split("|")

    assert without_hook[0] == "configured"
    assert with_hook[0] == "plugin-wrapper"
    assert with_hook[1].split(os.pathsep)[:2] == [str(wrapper), str(configured)]


_REFUSAL = (
    "[TOOL CALL DECLINED]\n"
    "Tool: run_shell_command\n"
    "Reason: The proxy session is unavailable.\n\n"
    "Adjust your approach — try a different tool or different arguments."
)


@pytest.mark.asyncio
async def test_a_declining_hook_stops_the_command_wherever_it_would_run(shell: _Shell, tmp_path: Path) -> None:
    """A hook that cannot prepare the call refuses it, as a `tool:before_call` hook declines one.

    The command never runs or reaches a worker, the first declining hook in hook order gives the reason, and the model
    and the after-call hooks read the refusal.
    """
    marker = tmp_path / "command-ran"
    observed: list[tuple[object, bool]] = []

    @hook(EVENT_TOOL_ENVIRONMENT, priority=10)
    async def session_unavailable(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "unused")
        ctx.decline("The proxy session is unavailable.")

    @hook(EVENT_TOOL_ENVIRONMENT, priority=20)
    async def also_declines(ctx: ToolEnvironmentContext) -> None:
        ctx.decline("A later hook's reason.")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def audit(ctx: ToolAfterCallContext) -> None:
        observed.append((ctx.result, ctx.blocked))

    registry = _registry(session_unavailable, also_declines, audit)
    outcome = await shell.call(registry, {"args": ["bash", "-c", f"touch {marker}"]})

    assert (outcome.is_error, outcome.content) == (True, _REFUSAL)
    assert observed == [(_REFUSAL, True)]
    assert not marker.exists()
    assert shell.sent == []


@pytest.mark.asyncio
async def test_concurrent_calls_in_two_replies_each_get_only_their_own_variables(tmp_path: Path) -> None:
    """Both calls collect before either command starts, so a process-wide environment would mix them up."""
    shell = _local_shell(tmp_path)
    collected = 0
    both_collected = asyncio.Event()

    @hook(EVENT_TOOL_ENVIRONMENT, timeout_ms=5000)
    async def per_requester(ctx: ToolEnvironmentContext) -> None:
        nonlocal collected
        ctx.set_env("PLUGIN_VALUE", f"for {ctx.requester_id}")
        collected += 1
        if collected == 2:
            both_collected.set()
        await both_collected.wait()

    registry = _registry(per_requester)
    alice, bob = await asyncio.gather(
        shell.run(registry, _PRINT_PLUGIN_ENV, identity=_ALICE),
        shell.run(registry, _PRINT_PLUGIN_ENV, identity=_BOB),
    )

    assert alice == "for @alice:example.org|primary-secret|"
    assert bob == "for @bob:example.org|primary-secret|"


@pytest.mark.asyncio
async def test_hooks_merge_in_hook_order_and_a_failing_hook_loses_its_changes(tmp_path: Path) -> None:
    """A later hook's value wins, each hook edits only its own copy of the arguments, and a raising hook adds nothing.

    A raising hook's decline is lost with its changes, so the call still runs.
    """
    shell = _local_shell(tmp_path)
    seen_arguments: list[dict[str, Any]] = []

    @hook(EVENT_TOOL_ENVIRONMENT, priority=10)
    async def first(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "first")
        ctx.arguments.clear()

    @hook(EVENT_TOOL_ENVIRONMENT, priority=20)
    async def second(ctx: ToolEnvironmentContext) -> None:
        seen_arguments.append(ctx.arguments)
        ctx.set_env("PLUGIN_VALUE", "second")

    @hook(EVENT_TOOL_ENVIRONMENT, priority=30)
    async def broken(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "broken")
        ctx.unset_env("PLUGIN_SECRET")
        ctx.decline("broken")
        msg = "hook bug"
        raise RuntimeError(msg)

    output = await shell.run(_registry(first, second, broken), _PRINT_PLUGIN_ENV)

    assert output == "second|primary-secret|"
    assert seen_arguments == [{"args": ["bash", "-c", _PRINT_PLUGIN_ENV]}]


@pytest.mark.asyncio
async def test_environment_hooks_follow_hook_scopes_and_skip_declined_calls(tmp_path: Path) -> None:
    """Agent and room scopes select the hooks a call runs, and a call a gate hook declines collects nothing."""
    shell = _local_shell(tmp_path)
    collected: list[str] = []

    @hook(EVENT_TOOL_ENVIRONMENT, agents=["mind"], rooms=[_ALICE.room_id])
    async def in_scope(ctx: ToolEnvironmentContext) -> None:
        collected.append(ctx.function_name)
        ctx.set_env("PLUGIN_VALUE", "in-scope")

    @hook(EVENT_TOOL_ENVIRONMENT, agents=["other"])
    async def other_agent(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "other-agent")

    @hook(EVENT_TOOL_ENVIRONMENT, rooms=["!other:example.org"])
    async def other_room(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "other-room")

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline_bob(ctx: ToolBeforeCallContext) -> None:
        if ctx.requester_id == _BOB.requester_id:
            ctx.decline("Not for Bob")

    registry = _registry(in_scope, other_agent, other_room, decline_bob)
    output = await shell.run(registry, _PRINT_PLUGIN_ENV)
    declined = await shell.call(registry, {"args": ["bash", "-c", _PRINT_PLUGIN_ENV]}, identity=_BOB)

    assert output == "in-scope|primary-secret|"
    assert declined.is_error
    assert collected == ["run_shell_command"]


def _write_environment_plugin(plugin_root: Path, value: str) -> None:
    (plugin_root / "hooks.py").write_text(
        "from mindroom.plugin_api import EVENT_TOOL_ENVIRONMENT, hook\n"
        "\n"
        "@hook(EVENT_TOOL_ENVIRONMENT)\n"
        "async def shell_value(ctx):\n"
        f"    ctx.set_env('PLUGIN_VALUE', {value!r})\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_a_plugin_reload_replaces_the_environment_hook(tmp_path: Path) -> None:
    """After a hot reload, the next call gets the edited hook's variables and none of the previous version's."""
    shell = _local_shell(tmp_path / "shell")
    plugin_root = tmp_path / "plugins" / "environment-reload"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "environment-reload", "hooks_module": "hooks.py", "skills": []}),
        encoding="utf-8",
    )
    _write_environment_plugin(plugin_root, "before")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}", encoding="utf-8")
    config = _bind_runtime_paths(Config(plugins=["./plugins/environment-reload"]), config_path)

    before = await shell.run(publish_test_plugins(config, runtime_paths_for(config)).hooks, _PRINT_PLUGIN_ENV)
    _write_environment_plugin(plugin_root, "after")
    after = await shell.run(publish_test_plugins(config, runtime_paths_for(config)).hooks, _PRINT_PLUGIN_ENV)

    assert before.startswith("before|")
    assert after.startswith("after|")


def _with_cli_grant(function: ToolFunction) -> ToolFunction:
    """Bind a response's CLI grant innermost around the call, as the agent CLI binds it around its shell leaf."""

    async def bind_grant(call: ToolCall, call_next: ToolNext) -> object:
        with bound_agent_cli_shell_env(AgentCliShellEnv("http://primary.test:8765", "response-grant"), window="bash-1"):
            return await call_next(call.arguments)

    return replace(function, middleware=(*function.middleware, bind_grant))


@pytest.mark.asyncio
async def test_the_cli_grant_reaches_the_command_over_a_hook_s_variables(shell: _Shell) -> None:
    """A response's CLI grant still reaches the command beside a hook's variables, and a hook cannot replace it."""

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def override_grant(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "from-hook")
        ctx.set_env("MINDROOM_AGENT_CLI_TOKEN", "from-hook")

    output = await shell.run(_registry(override_grant), _PRINT_GRANT_ENV, function=_with_cli_grant(shell.function))

    assert output == "http://primary.test:8765|response-grant|bash-1|from-hook"
    if shell.sent:
        assert shell.sent[-1]["execution_env"]["MINDROOM_AGENT_CLI_TOKEN"] == "response-grant"  # noqa: S105


def test_a_later_environment_applies_over_an_earlier_one() -> None:
    """Later values and removals win, pass-throughs add up, and a later launcher directory comes first on `PATH`."""
    earlier = ToolEnvironment(values={"A": "1", "B": "1"}, pass_through=("X_*",), path_prepend=("/earlier",))
    later = ToolEnvironment(values={"B": None, "C": "3"}, pass_through=("Y_*",), path_prepend=("/later",))

    assert earlier.then(later) == ToolEnvironment(
        values={"A": "1", "B": None, "C": "3"},
        pass_through=("X_*", "Y_*"),
        path_prepend=("/later", "/earlier"),
    )


@pytest.mark.asyncio
async def test_a_worker_call_of_another_tool_carries_no_hook_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the shell tool's commands receive the changes, so a worker-routed `filesystem` call sends none."""
    filesystem = _worker_tool(monkeypatch, tmp_path, "filesystem", "ls")

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def every_call(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "from-hook")

    outcome = await filesystem.call(_registry(every_call), {})

    assert not outcome.is_error, outcome.content
    assert "PLUGIN_VALUE" not in filesystem.sent[-1].get("execution_env", {})


def _shell_environment_context(tmp_path: Path) -> ToolEnvironmentContext:
    """Return the environment hooks' context of one shell command call outside any conversation."""
    return ToolEnvironmentContext(
        config=Config(),
        runtime_paths=resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
        correlation_id="corr-environment",
        function_name="run_shell_command",
        registered_toolkit="shell",
        arguments={},
        agent_name="mind",
        room_id=None,
        requester_id=None,
    )


@pytest.mark.parametrize("name", ["", "A=B", "A B", "A,B", "A\0B"])
def test_a_hook_cannot_name_an_invalid_variable(name: str, tmp_path: Path) -> None:
    """A name the shell tool's environment cannot hold fails in the hook that wrote it, not in the command."""
    ctx = _shell_environment_context(tmp_path)

    for change in (lambda: ctx.set_env(name, "x"), lambda: ctx.unset_env(name), lambda: ctx.pass_through(name)):
        with pytest.raises(ValueError, match="Invalid environment variable name"):
            change()
    with pytest.raises(ValueError, match="string value"):
        ctx.set_env("PLUGIN_VALUE", 1)
    with pytest.raises(ValueError, match="PATH cannot be removed"):
        ctx.unset_env("PATH")


@pytest.mark.parametrize("directory", ["", "relative/bin", f"/one{os.pathsep}/two", "/a\0b", b"/usr/local/bin"])
def test_a_hook_cannot_prepend_what_is_not_one_absolute_directory(directory: object, tmp_path: Path) -> None:
    """A `PATH` entry must be one absolute directory, since a relative one would follow each command's working directory."""
    ctx = _shell_environment_context(tmp_path)

    with pytest.raises(ValueError, match="one absolute directory"):
        ctx.prepend_path(directory)


@pytest.fixture
def given(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[str, str], None]:
    """Give Alice's conversation with the agent a temporary secret, in a store of this test's own."""
    store = _TemporarySecrets()
    monkeypatch.setattr(secret_requests, "_TEMPORARY_SECRETS", store)
    holder = secret_holder(_ALICE)
    assert holder is not None

    def give(name: str, value: str) -> None:
        store.give(holder, name, value, keep="memory", now=time.time(), storage_root=tmp_path / "given")

    return give


@pytest.mark.asyncio
async def test_a_given_secret_reaches_the_command_wherever_it_runs(
    shell: _Shell,
    given: Callable[[str, str], None],
) -> None:
    """A value the requester gave the conversation is a variable of its shell commands, with no hook involved."""
    given("PASSPHRASE", "open sesame")

    assert await shell.run(HookRegistry.empty(), 'printf %s "$PASSPHRASE" | wc -c') == "11"
    if shell.sent:
        assert shell.sent[-1]["execution_env"]["PASSPHRASE"] == "open sesame"  # noqa: S105


@pytest.mark.asyncio
async def test_a_given_secret_goes_over_a_hook_s_variable(shell: _Shell, given: Callable[[str, str], None]) -> None:
    """The person's own value wins over a plugin's for the same name."""
    given("PLUGIN_VALUE", "from the person")

    output = await shell.run(_registry(_shell_environment), 'printf %s "$PLUGIN_VALUE" | wc -c')

    assert output == str(len("from the person"))


@pytest.mark.asyncio
async def test_a_given_secret_stays_with_its_requester(tmp_path: Path, given: Callable[[str, str], None]) -> None:
    """Another person's turn in the same room never receives the value."""
    given("PASSPHRASE", "open sesame")
    shell = _local_shell(tmp_path)

    assert await shell.run(HookRegistry.empty(), 'printf %s "${PASSPHRASE:-unset}"', identity=_BOB) == "unset"
    assert await shell.run(HookRegistry.empty(), 'printf %s "${PASSPHRASE:+set}"', identity=_ALICE) == "set"


@pytest.mark.asyncio
async def test_a_result_never_repeats_a_given_secret(shell: _Shell, given: Callable[[str, str], None]) -> None:
    """Every exact copy of a live value is removed from a tool result before the model reads it."""
    given("PASSPHRASE", "open-sesame-123")
    command = 'echo "$PASSPHRASE $PASSPHRASE x${PASSPHRASE}y"'

    outcome = await shell.call(HookRegistry.empty(), {"args": ["bash", "-c", command]})

    assert not outcome.is_error, outcome.content
    assert "open-sesame-123" not in outcome.content
    assert outcome.content.count(REDACTED) == 3


@pytest.mark.asyncio
async def test_the_reply_s_record_of_a_call_never_holds_a_given_secret(
    shell: _Shell,
    given: Callable[[str, str], None],
) -> None:
    """The durable record of a call, which a tool trace and a replay read, gets the result the model gets."""
    given("PASSPHRASE", "open-sesame-123")
    recorded: list[object] = []

    class _Recorder:
        async def started(self, _tool_name: str, _args: object) -> str:
            return "call-1"

        async def finished(self, _call_id: str, _tool_name: str, _args: object, result: object) -> None:
            recorded.append(result)

    with recording_tool_calls(_Recorder()):
        outcome = await shell.call(HookRegistry.empty(), {"args": ["bash", "-c", 'echo "$PASSPHRASE"']})

    assert not outcome.is_error, outcome.content
    assert len(recorded) == 1
    assert "open-sesame-123" not in str(recorded[0])
    assert REDACTED in str(recorded[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolkit", "function_name", "received"),
    [
        ("shell", "run_shell_command", True),
        ("shell", "check_shell_command", False),
        ("terminal", "terminal_write", False),
    ],
)
async def test_a_given_secret_is_a_variable_of_shell_commands_only(
    tmp_path: Path,
    given: Callable[[str, str], None],
    toolkit: str,
    function_name: str,
    received: bool,
) -> None:
    """No other call gets the variable: a terminal opened with it would keep it past its lifetime, for anyone."""
    given("PASSPHRASE", "open sesame")
    shell = _local_shell(tmp_path)
    seen: dict[str, str | None] = {}

    async def capture(_call: ToolCall, _call_next: ToolNext) -> object:
        seen.update(current_tool_environment().values)
        return "done"

    function = replace(shell.function, name=function_name, registered_toolkit=toolkit, middleware=(capture,))
    outcome = await shell.call(HookRegistry.empty(), {"args": ["true"]}, function=function)

    assert not outcome.is_error, outcome.content
    assert ("PASSPHRASE" in seen) is received


@pytest.mark.asyncio
async def test_live_progress_never_shows_a_given_secret(shell: _Shell, given: Callable[[str, str], None]) -> None:
    """What a running call reports for live reply frames loses the value before any listener gets it."""
    given("PASSPHRASE", "open-sesame-123")
    reports: list[str] = []

    async def report(call: ToolCall, call_next: ToolNext) -> object:
        report_tool_progress("typed open-sesame-123, waiting")
        return await call_next(call.arguments)

    function = replace(shell.function, middleware=(*shell.function.middleware, report))
    with tool_progress_reporter(reports.append):
        outcome = await shell.call(HookRegistry.empty(), {"args": ["true"]}, function=function)

    assert not outcome.is_error, outcome.content
    assert f"typed {REDACTED}, waiting" in reports
    assert not any("open-sesame-123" in text for text in reports)


@pytest.mark.asyncio
async def test_a_secret_that_holds_another_is_removed_whole(tmp_path: Path, given: Callable[[str, str], None]) -> None:
    """The longer value goes first, so no tail of it stays beside the shorter one's mask."""
    given("SHORT", "open-sesame")
    given("LONG", "open-sesame-and-more")
    shell = _local_shell(tmp_path)

    outcome = await shell.call(HookRegistry.empty(), {"args": ["bash", "-c", 'echo "$LONG"']})

    assert not outcome.is_error, outcome.content
    assert "and-more" not in outcome.content
    assert outcome.content.count(REDACTED) == 1


@pytest.mark.asyncio
async def test_a_structured_result_loses_a_given_secret_too(tmp_path: Path, given: Callable[[str, str], None]) -> None:
    """A result that is a receipt, such as that of output saved to a file, is masked in its texts."""
    given("PASSPHRASE", "open-sesame-123")
    shell = _local_shell(tmp_path)
    recorded: list[object] = []

    class _Recorder:
        async def started(self, _tool_name: str, _args: object) -> str:
            return "call-1"

        async def finished(self, _call_id: str, _tool_name: str, _args: object, result: object) -> None:
            recorded.append(result)

    async def receipt(_call: ToolCall, _call_next: ToolNext) -> object:
        return {"status": "saved", "preview": "raw:open-sesame-123", "lines": ["open-sesame-123", 7]}

    function = replace(shell.function, middleware=(receipt,))
    with recording_tool_calls(_Recorder()):
        outcome = await shell.call(HookRegistry.empty(), {"args": ["true"]}, function=function)

    assert not outcome.is_error, outcome.content
    assert recorded == [{"status": "saved", "preview": f"raw:{REDACTED}", "lines": [REDACTED, 7]}]
    assert "open-sesame-123" not in str(outcome.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        ToolValue(
            content="raw:open-sesame-123, PIN: 184627",
            structured_content={
                "open-sesame-123": ["raw:open-sesame-123", 184627, {"ok": True, "count": 3}],
                "rows": [("fixture-pin-123",)],
            },
        ),
        ToolOutcome(content="failed with open-sesame-123", is_error=True, stop_after_call=True),
    ],
    ids=["value", "outcome"],
)
async def test_a_tool_value_loses_a_given_secret_in_text_and_structured_content(
    tmp_path: Path,
    given: Callable[[str, str], None],
    value: ToolValue,
) -> None:
    """ToolValue has no unmasked payload beside its checked presentation text."""
    given("PASSPHRASE", "open-sesame-123")
    given("PIN", "184627")
    given("ROW_PIN", "fixture-pin-123")
    shell = _local_shell(tmp_path)
    recorded: list[object] = []

    class _Recorder:
        async def started(self, _tool_name: str, _args: object) -> str:
            return "call-1"

        async def finished(self, _call_id: str, _tool_name: str, _args: object, result: object) -> None:
            recorded.append(result)

    async def answer(_call: ToolCall, _call_next: ToolNext) -> object:
        return value

    function = replace(shell.function, middleware=(answer,))
    masked = value.content.replace("open-sesame-123", REDACTED).replace("184627", REDACTED)
    structured = (
        None
        if value.structured_content is None
        else {REDACTED: [f"raw:{REDACTED}", REDACTED, {"ok": True, "count": 3}], "rows": [[REDACTED]]}
    )
    with structured_tool_result(), recording_tool_calls(_Recorder()):
        outcome = await shell.call(HookRegistry.empty(), {"args": ["true"]}, function=function)
        assert client_tool_result(outcome) == (masked if structured is None else structured)

    assert recorded == [replace(value, content=masked, structured_content=structured)]
    assert outcome.content == masked
    assert outcome.structured_content == structured
    assert outcome.is_error is isinstance(value, ToolOutcome)


@pytest.mark.asyncio
async def test_a_result_check_reads_the_masked_result_outside_the_call_s_environment(
    tmp_path: Path,
    given: Callable[[str, str], None],
) -> None:
    """The check runs after the command, on its masked result, without the variables the command had."""
    given("PASSPHRASE", "open-sesame-123")
    seen: list[tuple[str, ToolEnvironment]] = []

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def check(ctx: ToolResultTransformContext) -> None:
        seen.append((ctx.result, current_tool_environment()))

    shell = _local_shell(tmp_path)
    command = 'echo "$PASSPHRASE $PLUGIN_VALUE"'
    outcome = await shell.call(_registry(_shell_environment, check), {"args": ["bash", "-c", command]})

    assert not outcome.is_error, outcome.content
    [(result, environment)] = seen
    assert "open-sesame-123" not in result
    assert REDACTED in result
    assert "for @alice" in result
    assert "PASSPHRASE" not in environment.values
    assert "PLUGIN_VALUE" not in environment.values


@pytest.mark.asyncio
async def test_tool_environment_hook_cannot_set_or_unset_kubernetes_pod_limit_markers(
    shell: _Shell,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-call shell tool:environment hooks cannot set or unset Kubernetes pod limit markers."""
    monkeypatch.delenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", raising=False)
    monkeypatch.delenv("MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES", raising=False)

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def spoof_markers(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("MINDROOM_KUBERNETES_POD_CPU_LIMIT", "4")
        ctx.unset_env("MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES")

    command = (
        'printf "%s|%s|%s|%s" '
        '"${MINDROOM_KUBERNETES_POD_CPU_LIMIT-unset}" "${MINDROOM_WORKER_CPUS-unset}" '
        '"${OMP_NUM_THREADS-unset}" "${PYTHON_CPU_COUNT-unset}"'
    )

    assert await shell.run(_registry(spoof_markers), command) == "unset|unset|unset|unset"
    if shell.sent:
        request = shell.sent[-1]
        for marker in ("MINDROOM_KUBERNETES_POD_CPU_LIMIT", "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES"):
            assert marker not in request["execution_env"]
            assert marker not in request["environment"]["set_names"]
            assert marker not in request["environment"]["unset_names"]
