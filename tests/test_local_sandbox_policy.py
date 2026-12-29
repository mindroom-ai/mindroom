"""Configuration, child environments, and backend command construction without kernel dependencies."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
import yaml

from mindroom.constants import resolve_runtime_paths
from mindroom.shell import _bwrap, _seatbelt, local_sandbox, process, runner
from mindroom.shell.background_scope import shell_background_scope
from mindroom.shell.environment import sandbox_command_environment
from mindroom.shell.local_sandbox import LocalSandboxError, LocalSandboxPolicy
from mindroom.shell.process import ManagedProcess
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system.declarations import ConfigField, ToolValidationInfo
from mindroom.tool_system.progress import structured_tool_result
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import (
    ToolConfigOverrideError,
    offered_functions,
    resolve_tool_settings,
    validate_authored_tool_entry_overrides,
)
from mindroom.tool_system.tool_environment import (
    ToolEnvironment,
    collected_primary_shell_broker_environment,
    collected_tool_environment,
)
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tools import shell

if TYPE_CHECKING:
    from collections.abc import Sequence


def _policy(root: Path) -> LocalSandboxPolicy:
    for path in (root / "home", root / "config", root / "storage" / "workspace"):
        path.mkdir(parents=True, exist_ok=True)
    return LocalSandboxPolicy(
        mode="workspace_write",
        network="off",
        host_home=root / "home",
        config_dir=root / "config",
        storage_root=root / "storage",
        workspace=root / "storage" / "workspace",
    )


def test_personal_model_credentials_are_sensitive(tmp_path: Path) -> None:
    """Keep the primary-only credential tree protected even before a user connects a model account."""
    policy = _policy(tmp_path)
    assert policy.storage_root / "primary_runtime_scoped_credentials" in local_sandbox._sensitive_paths(policy)


@pytest.mark.parametrize("relative", ["agent_state/agents/other/sessions", "tracking/agents/other"])
def test_sandbox_refuses_workdir_grants_in_primary_state(tmp_path: Path, relative: str) -> None:
    """An explicit workdir grant cannot expose another agent's sessions or tracking records."""
    policy = _policy(tmp_path)
    workdir = policy.storage_root / relative
    workdir.mkdir(parents=True)
    with pytest.raises(LocalSandboxError, match="Unsafe local shell sandbox root"):
        local_sandbox.prepare_local_sandbox(replace(policy, workdir_root=workdir), ["true"], {}, str(workdir))


@pytest.mark.parametrize(
    ("authored", "error"),
    [
        ("local_sandbox: off", 'write "off" in quotes'),
        ("local_sandbox_network: off", 'write "off" in quotes'),
        ("local_sandbox: typo", "expected one of off, read_only, workspace_write"),
        ("local_sandbox: 'off'\nlocal_sandbox_network: full", "local_sandbox_network must be"),
        ("local_sandbox_network: 'online'", "expected one of off, broker_only, full"),
    ],
)
def test_invalid_authored_select(authored: str, error: str) -> None:
    """The YAML parser's bare-off coercion is reported alongside normal enum errors."""
    with pytest.raises(ToolConfigOverrideError, match=error):
        validate_authored_tool_entry_overrides(
            "shell",
            yaml.safe_load(authored),
            tool_metadata=builtin_tool_registry().entries,
        )


def test_browser_select_keeps_constructor_normalization(tmp_path: Path) -> None:
    """Only shell sandbox modes require exact option values before construction."""
    tools = builtin_tool_registry()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    mixed_case = {"default_target": "Host"}
    assert validate_authored_tool_entry_overrides("browser", mixed_case, tool_metadata=tools.entries) == mixed_case
    assert (
        resolve_tool_settings(
            "browser",
            paths,
            tools=tools,
            worker_target=None,
            credential_overrides=mixed_case,
        ).values["default_target"]
        == "Host"
    )


def test_stored_select_and_effective_combination(tmp_path: Path) -> None:
    """Stored invalid values fail, as does a non-off network on an effectively off shell."""
    tools = builtin_tool_registry()
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    with pytest.raises(ToolConfigOverrideError, match="expected one of"):
        resolve_tool_settings(
            "shell",
            paths,
            tools=tools,
            worker_target=None,
            credential_overrides={"local_sandbox": "typo"},
        )
    with pytest.raises(ToolConfigOverrideError, match="local_sandbox_network must be"):
        resolve_tool_settings(
            "shell",
            paths,
            tools=tools,
            worker_target=None,
            credential_overrides={"local_sandbox_network": "full"},
        )
    settings = resolve_tool_settings(
        "shell",
        paths,
        tools=tools,
        worker_target=None,
        credential_overrides={"local_sandbox": "read_only"},
        tool_config_overrides={"local_sandbox_network": "full"},
    )
    assert settings.values["local_sandbox_network"] == "full"
    metadata = tools.entries["shell"]
    # Settings predict the configured functions before runtime worker availability is applied.
    assert offered_functions(metadata, settings.values)[0] == {
        "run_shell_command",
        "run_unsandboxed_shell_command",
        "run_worker_command",
    }
    assert offered_functions(metadata, {**settings.values, "enable_run_shell_command": False})[0] == set()
    assert offered_functions(metadata, {})[0] == {"run_shell_command", "run_worker_command"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["workspace_write", "read_only"])
async def test_tool_ignores_every_untrusted_environment_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: local_sandbox.LocalSandboxMode,
) -> None:
    """Exercise environment selection at the toolkit entrypoint, not just the pure helper."""
    policy = _policy(tmp_path)
    build = policy.workspace / "build"
    build.mkdir()
    (policy.config_dir / ".env").write_text("EXTRA_DOTENV=not-exported\n")
    bin_dir = tmp_path / "canonical-bin"
    bin_dir.mkdir()
    symlink = tmp_path / "profile-bin"
    symlink.symlink_to(bin_dir, target_is_directory=True)
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={
            "HOME": str(policy.host_home),
            "PATH": str(symlink),
            "EXTRA_URL": "allowed",
            "EXTRA_PROXY": "secret",
            "HTTP_PROXY": "ambient",
            "OPENAI_API_KEY": "ambient",
            "MINDROOM_AGENT_CLI_TOKEN": "live grant",
            "EXTRA_CA": "allowed",
        },
    )
    monkeypatch.setenv("UNLISTED_SECRET", "ambient")
    run = AsyncMock(return_value=runner.ShellRunResult("ok"))
    monkeypatch.setattr(shell, "run_foreground", run)
    toolkit = shell.shell_tools()(
        base_dir=policy.workspace,
        local_sandbox=mode,
        runtime_paths=paths,
        extra_env_passthrough="EXTRA_*, MINDROOM_*, HTTP_PROXY",
        allow_without_worker=True,
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    with structured_tool_result() as metadata:
        refused = await function.entrypoint(args="true", workdir="~/missing")
    assert isinstance(refused, ToolOutcome)
    assert refused.is_error
    assert metadata == {"not_started": True}
    run.assert_not_awaited()
    with (
        collected_tool_environment(ToolEnvironment(values={"PLUGIN": "secret", "GIVEN": "secret"})),
        collected_primary_shell_broker_environment(
            ToolEnvironment(values={"HTTPS_PROXY": "broker", "SSL_CERT_FILE": "private"}),
        ),
    ):
        assert await function.entrypoint(args="true", workdir="~/build") == "ok"
    called = run.await_args.kwargs
    child = called["env"]
    assert called["cwd"] == str(build.resolve())
    assert child["MINDROOM_AGENT_WORKSPACE"] == str(policy.workspace)
    assert child.get("HOME") == (str(policy.workspace) if mode == "workspace_write" else None)
    assert child["PATH"] == str(bin_dir)
    assert child["EXTRA_URL"] == child["EXTRA_CA"] == "allowed"
    assert not child.keys() & {
        "PLUGIN",
        "GIVEN",
        "UNLISTED_SECRET",
        "OPENAI_API_KEY",
        "MINDROOM_AGENT_CLI_TOKEN",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "MINDROOM_STORAGE_PATH",
        "MINDROOM_CONFIG_PATH",
        "EXTRA_DOTENV",
        "EXTRA_PROXY",
        "SSL_CERT_FILE",
    }
    assert called["sandbox"].broker_env is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_local_sandbox_does_not_override_worker_requirement(tmp_path: Path) -> None:
    """The primary's worker requirement is checked before even a sandboxed call prepares a command."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    toolkit = shell.shell_tools()(base_dir=tmp_path, local_sandbox="read_only", runtime_paths=paths)
    for name, kwargs in [("run_shell_command", {}), ("run_unsandboxed_shell_command", {"justification": "test"})]:
        function = toolkit_function(toolkit, name)
        assert function is not None
        result = await function.entrypoint(args="true", **kwargs)
        assert isinstance(result, ToolOutcome)
        assert "only in a worker" in result.content


def test_bwrap_order_and_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep RO system trees, merged-usr symlinks, tmpfs, and sensitive masks in the right order."""
    usr = tmp_path / "usr"
    policy = _policy(usr)
    stage = tmp_path / "stage"
    stage.mkdir()
    nested = policy.workspace / "private"
    nested.mkdir()
    nix_store = tmp_path / "nix" / "store"
    nix_store.mkdir(parents=True)
    (usr / "bin").mkdir(parents=True)
    linked_bin = tmp_path / "bin"
    linked_bin.symlink_to("usr/bin", target_is_directory=True)
    monkeypatch.setattr(_bwrap, "_SYSTEM", (str(usr), str(linked_bin), str(nix_store)))
    monkeypatch.setattr(_bwrap, "_SYSTEM_LINKS", ())
    command, fds = _bwrap.command(
        ("/bin/bwrap", True),
        ["echo", "ok"],
        cwd=policy.workspace,
        mounts=[(policy.workspace, True)],
        hidden=(policy.storage_root,),
        deny=(nested,),
        stage=stage,
        temp=stage / "tmp",
        network="off",
        certs=(),
        broker_socket=None,
        interpreter="/absolute/python",
    )
    assert fds == ()
    assert command[command.index("--symlink") + 1 :][:2] == ["usr/bin", str(linked_bin)]
    assert command[command.index(str(nix_store)) - 1 :][:3] == ["--ro-bind", str(nix_store), str(nix_store)]
    assert command.index("--tmpfs") < command.index(str(policy.storage_root)) < command.index(str(policy.workspace))
    assert command.index(str(policy.workspace)) < command.index(str(nested))
    assert (stage / "mask-0" / "workspace").is_dir()
    assert command[command.index(str(nested)) - 2 :][:3] == ["--ro-bind", str(stage / "empty"), str(nested)]
    assert command[-5:] == ["--chdir", str(policy.workspace), "--", "echo", "ok"]
    assert {"--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net"} <= set(command)
    assert "--new-session" not in command
    assert "/" not in command


@pytest.mark.parametrize("network", ["off", "broker_only", "full"])
def test_seatbelt_canonical_rules(tmp_path: Path, network: str) -> None:
    """Missing deny targets, quoting, and last-match ordering all survive SBPL generation."""
    root = tmp_path / 'dir"with\\escapes'
    root.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(root, target_is_directory=True)
    denied = alias / "missing" / "private"
    profile = _seatbelt.profile(
        mounts=[(root, True)],
        hidden=(root.parent,),
        deny=(denied,),
        certs=(),
        temp=tmp_path / "temp",
        network=network,
        broker_port=12345,
    )
    assert "(deny default)" in profile
    assert "com.apple.securityd" not in profile
    assert ("localhost:12345" in profile) == (network == "broker_only")
    assert ("(allow network-outbound (remote ip))" in profile) == (network == "full")
    assert "(allow network-outbound)" not in profile
    assert ("mDNSResponder" in profile) == (network == "full")
    assert r"dir\"with\\escapes/missing/private" in profile
    assert profile.index("(deny file-read* file-write*") < profile.rindex("(allow file-read* file-write*")
    assert profile.rindex("(deny file-read* file-write*") > profile.rindex("(allow file-read* file-write*")
    with pytest.raises(ValueError, match="control characters"):
        _seatbelt.profile(
            mounts=[],
            hidden=(),
            deny=(root / "bad\n",),
            certs=(),
            temp=root,
            network="off",
            broker_port=None,
        )


@pytest.mark.parametrize("unsafe_root", ["root", "host_home", "storage_root", "config_dir", "outside"])
def test_rejects_broad_roots_and_unconfined_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_root: str,
) -> None:
    """Allow the normal workspace below storage, but reject mounting a containing root or using an external cwd."""
    policy = _policy(tmp_path)
    monkeypatch.setattr(local_sandbox, "_probe_local_sandbox", lambda: ("/bin/bwrap", True))
    roots = {
        "root": Path("/"),
        "host_home": policy.host_home,
        "storage_root": policy.storage_root,
        "config_dir": policy.config_dir,
    }
    if unsafe_root != "outside":
        policy = replace(policy, workspace=roots[unsafe_root])
    with pytest.raises(LocalSandboxError, match=r"root|workdir"):
        local_sandbox.prepare_local_sandbox(policy, ["true"], {}, str(tmp_path) if unsafe_root == "outside" else None)


@pytest.mark.parametrize("grant", ["workdir", "shared_ro", "shared_rw"])
def test_prepare_refuses_other_grants_containing_a_credential(tmp_path: Path, grant: str) -> None:
    """Direct runner calls must validate thread workdirs and shared roots, not just the workspace."""
    policy = _policy(tmp_path)
    root = tmp_path / grant
    root.mkdir()
    credential = root / "token"
    credential.touch()
    policy = replace(policy, deny_paths=(credential,))
    if grant == "workdir":
        policy = replace(policy, workdir_root=root)
    else:
        policy = replace(policy, shared_roots=((root, grant == "shared_rw"),))
    with pytest.raises(LocalSandboxError, match="Unsafe local shell sandbox root"):
        local_sandbox.prepare_local_sandbox(policy, ["true"], {}, None)


@pytest.mark.asyncio
async def test_sandbox_wraps_inside_managed_idle_launchers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The final execution order is systemd-run → chrt → ionice → sandbox → command."""
    cleanup = []
    policy = _policy(tmp_path)
    wrapped = ["/sandbox/bwrap", "--", "true"]
    monkeypatch.setattr(
        runner,
        "prepare_local_sandbox",
        lambda *_: local_sandbox.PreparedLocalSandbox(wrapped, {}, None, lambda: cleanup.append(True), (42,)),
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(process, "_find_program", lambda *_: wrapped[0])
    monkeypatch.setattr(process, "_idle_launcher", lambda: "/idle/chrt")
    monkeypatch.setattr(process, "_idle_io_launcher", lambda: "/idle/ionice")
    monkeypatch.setattr(
        process,
        "_systemd_slice_launcher",
        lambda: process._SystemdSliceLauncher(
            prefix=("/idle/systemd-run",),
            slice_name="work.slice",
            slice_cgroup_dir=tmp_path,
            bus_env=(),
            env_bin="/idle/env",
        ),
    )
    spawned: list[Sequence[str]] = []

    async def record(*argv: str, **kwargs: object) -> asyncio.subprocess.Process:
        assert kwargs["pass_fds"] == (42,)
        spawned.append(argv)
        msg = "sandbox launcher missing"
        raise FileNotFoundError(msg)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    response = await runner.run_foreground(
        argv=["true"],
        env={},
        cwd=None,
        tail=100,
        timeout=5,
        sandbox=policy,
        launch_failure_exits=True,
    )
    assert response.execution_error
    assert response.not_started
    assert response.return_code is None
    assert cleanup == [True]
    assert spawned[0][0] == "/idle/systemd-run"
    assert list(spawned[0][3:]) == ["/idle/chrt", "-i", "0", "/idle/ionice", "-c", "3", "--", *wrapped]


def test_broker_only_cannot_use_ambient_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the broker ContextVar can grant access; no plug-in may point the host relay elsewhere."""
    policy = replace(_policy(tmp_path), network="broker_only")
    monkeypatch.setattr(local_sandbox, "_probe_local_sandbox", lambda: ("/bin/bwrap", True))
    child = sandbox_command_environment(
        {"HTTPS_PROXY": "http://127.0.0.1:1234"},
        workspace=policy.workspace,
        workspace_writable=True,
        full_network=False,
        extra_env_passthrough="*",
        path_prepend=(),
    )
    for env in (None, {"HTTPS_PROXY": "http://fabricated-secret@external.invalid:1234"}):
        with pytest.raises(LocalSandboxError, match="egress_credentials") as exc:
            local_sandbox.prepare_local_sandbox(replace(policy, broker_env=env), ["true"], child, None)
        assert "fabricated-secret" not in str(exc.value)


def test_sandbox_path_falls_back_after_filtering_relative_entries(tmp_path: Path) -> None:
    """A relative-only exported PATH cannot select workspace commands or leave PATH empty."""
    child = sandbox_command_environment(
        {"PATH": "bin"},
        workspace=tmp_path,
        workspace_writable=True,
        full_network=False,
        extra_env_passthrough=None,
        path_prepend=(),
    )
    assert child["PATH"] == os.defpath


@pytest.mark.parametrize("extra_env_passthrough", [None, "*"])
def test_sandbox_drops_host_python_environment(tmp_path: Path, extra_env_passthrough: str | None) -> None:
    """Host Python configuration is reserved even when wildcard passthrough is enabled."""
    host = {"VIRTUAL_ENV": "/host/.mindroom-chat/.venv", "PYTHONPATH": "/host/python"}
    child = sandbox_command_environment(
        host,
        workspace=tmp_path,
        workspace_writable=True,
        full_network=False,
        extra_env_passthrough=extra_env_passthrough,
        path_prepend=(),
    )
    assert not child.keys() & host.keys()


@pytest.mark.asyncio
async def test_shell_reports_sandbox_setup_failure_as_not_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured callers can distinguish a setup refusal from an interrupted command."""
    policy = _policy(tmp_path)
    paths = resolve_runtime_paths(config_path=policy.config_dir / "config.yaml", storage_path=policy.storage_root)
    toolkit = shell.shell_tools()(
        runtime_paths=paths,
        base_dir=policy.workspace,
        local_sandbox="workspace_write",
        allow_without_worker=True,
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    run = AsyncMock(return_value=runner.ShellRunResult("Sandbox unavailable", execution_error=True, not_started=True))
    monkeypatch.setattr(shell, "run_foreground", run)
    with structured_tool_result() as metadata:
        result = await function.entrypoint(args="true")
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert metadata == {"not_started": True}


@pytest.mark.parametrize("options", [None, []])
def test_plugin_select_without_options_is_free_text(options: list[dict[str, str]] | None) -> None:
    """Plugins can declare a choice whose values aren't statically enumerated."""
    field = ConfigField(name="choice", label="Choice", type="select", options=options)
    info = ToolValidationInfo(name="plugin", config_fields=(field,))
    assert validate_authored_tool_entry_overrides(
        "plugin",
        {"choice": "plugin-owned"},
        tool_metadata={"plugin": info},
    ) == {"choice": "plugin-owned"}


@pytest.mark.asyncio
async def test_cancel_during_sandbox_preparation_releases_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preparation yields the loop, and cancelling its waiter cannot orphan the prepared sandbox."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    cleanup = threading.Event()
    spawn = AsyncMock()

    def prepare(*_args: object) -> local_sandbox.PreparedLocalSandbox:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return local_sandbox.PreparedLocalSandbox(["/not-launched"], {}, None, cleanup.set)

    monkeypatch.setattr(runner, "prepare_local_sandbox", prepare)
    monkeypatch.setattr(ManagedProcess, "spawn", spawn)
    async with asyncio.TaskGroup() as group:
        task = group.create_task(
            runner.run_foreground(
                argv=["true"],
                env={},
                cwd=None,
                tail=100,
                timeout=1,
                sandbox=_policy(tmp_path),
            ),
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
        finally:
            release.set()
    assert task.cancelled()
    assert cleanup.is_set()
    spawn.assert_not_awaited()


@pytest.mark.parametrize("field", ["local_sandbox", "local_sandbox_network"])
@pytest.mark.parametrize("value", ["typo", False, None])
def test_direct_shell_construction_requires_valid_sandbox_options(tmp_path: Path, field: str, value: object) -> None:
    """Direct construction cannot accidentally activate or disable an unrecognized mode."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    with pytest.raises(ValueError, match=f"{field} must be"):
        shell.shell_tools()(runtime_paths=paths, **{field: value})


def test_null_override_clears_stored_select(tmp_path: Path) -> None:
    """A null still resets an unrelated tool's constructor input, just like a text field."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    settings = resolve_tool_settings(
        "lumalabs",
        paths,
        tools=builtin_tool_registry(),
        worker_target=None,
        credential_overrides={"model": "ray-2"},
        tool_config_overrides={"model": None},
    )
    assert settings.values["model"] is None


@pytest.mark.asyncio
async def test_local_sandbox_never_hands_off_to_the_turn_pid_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit long timeout stays foreground; a managed top-level job can still wait without a timeout."""
    policy = _policy(tmp_path)
    paths = resolve_runtime_paths(
        config_path=policy.config_dir / "config.yaml",
        storage_path=policy.storage_root,
        process_env={},
    )
    toolkit = shell.shell_tools()(
        runtime_paths=paths,
        base_dir=policy.workspace,
        local_sandbox="workspace_write",
        allow_without_worker=True,
    )
    function = toolkit_function(toolkit, "run_shell_command")
    assert function is not None
    run = AsyncMock(return_value=runner.ShellRunResult("finished"))
    monkeypatch.setattr(shell, "run_foreground", run)
    async with shell_background_scope() as scope:
        handoff = AsyncMock()
        monkeypatch.setattr(scope.registry, "run_or_background", handoff)
        assert await function.entrypoint(args="true", kill_after=180) == "finished"
        handoff.assert_not_awaited()
        assert not scope.had_backgrounded
    assert run.await_args.kwargs["timeout"] == 180
    with job_control_context(JobControl()):
        assert await function.entrypoint(args="true") == "finished"
    assert run.await_args.kwargs["timeout"] is None
