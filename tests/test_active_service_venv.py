"""The running service's virtualenv must not become an agent command's target."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import venv
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest

from mindroom import agent_cli_launchers, runtime_env_policy
from mindroom.api import sandbox_exec, sandbox_runner
from mindroom.constants import RuntimePaths, build_execution_tool_env, shell_extra_env_values
from mindroom.runtime_env_policy import scrub_active_service_venv_path
from mindroom.shell.environment import sandbox_command_environment, shell_subprocess_env
from mindroom.shell.runner import run_foreground
from mindroom.tool_system.tool_environment import ToolEnvironment, collected_tool_environment
from mindroom.tools import shell
from mindroom.tools.shell import shell_tools
from mindroom.workers.backends.local import local_worker_state_paths_for_root
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION, ExecuteRequest

if TYPE_CHECKING:
    from mindroom.api.sandbox_worker_prep import PreparedWorkerRequest

_PYTHON_ENV = ("VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "UV_PROJECT_ENVIRONMENT", "UV_ACTIVE", "PYTHONHOME", "PYTHONPATH")


def _activate_service_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Simulate a service started under uv, only using directories owned by this test."""
    service = tmp_path / "service-venv"
    (service / "bin").mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(service))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "base-python"))
    monkeypatch.setattr(sys, "executable", str(service / "bin" / "python"))
    service_env = {
        "VIRTUAL_ENV": str(service),
        "VIRTUAL_ENV_PROMPT": "service-venv",
        "UV_PROJECT_ENVIRONMENT": str(service),
        "UV_ACTIVE": "1",
        "PYTHONHOME": str(service),
        "PYTHONPATH": str(service / "lib"),
        "PATH": os.pathsep.join((str(service / "bin"), os.defpath)),
    }
    for name, value in service_env.items():
        monkeypatch.setenv(name, value)
    return service_env


@pytest.fixture
def service_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Simulate the active service venv and its inherited Python settings."""
    return _activate_service_venv(tmp_path, monkeypatch)


def _runtime_paths(tmp_path: Path, service_env: dict[str, str]) -> RuntimePaths:
    return RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        process_env=service_env,
    )


@pytest.mark.parametrize("patterns", ["*", "UV_*"])
def test_shell_subprocess_drops_service_venv(service_env: dict[str, str], patterns: str) -> None:
    """Even wildcard passthrough must not select the active service venv."""
    passed = shell_extra_env_values(
        extra_env_passthrough=patterns,
        process_env=service_env | {"UV_CACHE_DIR": "/uv-cache"},
    )
    env = shell_subprocess_env(passed, call_environment=ToolEnvironment(), process_environ=service_env)

    assert {name: env[name] for name in _PYTHON_ENV if name in env} == {}
    assert env["PATH"] == os.defpath
    assert set(passed).isdisjoint(("UV_ACTIVE", "UV_PROJECT_ENVIRONMENT"))
    assert env["UV_CACHE_DIR"] == "/uv-cache"


def test_sandbox_command_drops_service_venv(tmp_path: Path, service_env: dict[str, str]) -> None:
    """OS sandboxing forbids inherited uv and Python settings even when they target other paths."""
    local_bin = tmp_path / "agent_cli_bin"
    env = sandbox_command_environment(
        service_env | {"UV_PROJECT_ENVIRONMENT": ".venv", "PYTHONHOME": "/other-python", "KEEP_FOR_SHELL": "yes"},
        workspace=tmp_path,
        workspace_writable=True,
        full_network=False,
        extra_env_passthrough="*",
        path_prepend=(str(local_bin),),
    )

    assert {name: env[name] for name in _PYTHON_ENV if name in env} == {}
    assert env["PATH"].split(os.pathsep) == [
        str(path.resolve()) for path in (local_bin, *map(Path, os.defpath.split(os.pathsep)))
    ]
    assert env["KEEP_FOR_SHELL"] == "yes"


def test_shell_proxy_payload_drops_service_venv(tmp_path: Path, service_env: dict[str, str]) -> None:
    """Remove service paths before sending the shell environment to a different worker."""
    runtime_paths = _runtime_paths(tmp_path, service_env)
    env = build_execution_tool_env("shell", runtime_paths, extra_env_passthrough="*", shell_process_env=service_env)

    assert {name: env[name] for name in _PYTHON_ENV if name in env} == {}
    assert env["PATH"] == os.defpath


def test_generic_subprocess_drops_service_venv(service_env: dict[str, str]) -> None:
    """The generic worker launcher does not inherit the service venv."""
    env = sandbox_exec.generic_subprocess_env()

    assert {name: env[name] for name in _PYTHON_ENV if name != "PYTHONPATH" and name in env} == {}
    assert env["PATH"] == os.defpath
    assert service_env["PYTHONPATH"] not in env["PYTHONPATH"].split(os.pathsep)


def test_worker_subprocess_keeps_prepared_venv(tmp_path: Path, service_env: dict[str, str]) -> None:
    """Prepared workers still use their own venv, not the service venv."""
    paths = local_worker_state_paths_for_root(tmp_path / "worker")
    env = sandbox_exec.worker_subprocess_env(paths)

    assert env["VIRTUAL_ENV"] == str(paths.venv_dir)
    assert "UV_PROJECT_ENVIRONMENT" not in env
    assert "UV_ACTIVE" not in env
    assert env["PATH"] == os.pathsep.join((str(paths.venv_dir / "bin"), os.defpath))
    assert service_env["PYTHONPATH"] not in env["PYTHONPATH"].split(os.pathsep)


def test_prepared_shell_env_scrubs_incoming_path_overlay(tmp_path: Path, service_env: dict[str, str]) -> None:
    """An incoming PATH overlay must not reintroduce the runner venv."""
    paths = local_worker_state_paths_for_root(tmp_path / "worker")
    prepared = cast("PreparedWorkerRequest", SimpleNamespace(paths=paths))
    request = ExecuteRequest(protocol=WORKER_PROTOCOL_VERSION, tool_name="shell", function_name="run_shell_command")
    local_bin = tmp_path / "agent_cli_bin"
    env = sandbox_runner._prepared_shell_execution_env(
        request,
        _runtime_paths(tmp_path, service_env),
        prepared,
        {"PATH": os.pathsep.join((str(local_bin), service_env["PATH"]))},
    )

    assert env is not None
    assert env["VIRTUAL_ENV"] == str(paths.venv_dir)
    assert env["PATH"] == os.pathsep.join((str(paths.venv_dir / "bin"), str(local_bin), os.defpath))


@pytest.mark.asyncio
@pytest.mark.parametrize("patterns", ["*", "UV_*"])
async def test_agent_shell_can_activate_its_own_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patterns: str,
) -> None:
    """Real subprocesses inherit no service venv but can still activate the worktree's venv."""
    bash = shutil.which("bash")
    uname = shutil.which("uname")
    assert bash is not None
    assert uname is not None
    # Python's activation script runs uname; on NixOS it is not in os.defpath.
    system_path = os.pathsep.join(dict.fromkeys((str(Path(uname).parent), *os.defpath.split(os.pathsep))))
    worktree = tmp_path / "worktree"
    worktree_venv = worktree / ".venv"
    venv.EnvBuilder(symlinks=True).create(worktree_venv)
    service_env = _activate_service_venv(tmp_path, monkeypatch)
    service_env["PATH"] = os.pathsep.join((str(Path(service_env["VIRTUAL_ENV"]) / "bin"), system_path))
    monkeypatch.setenv("PATH", service_env["PATH"])
    tool = shell_tools()(
        runtime_paths=_runtime_paths(tmp_path, service_env),
        base_dir=worktree,
        extra_env_passthrough=patterns,
        allow_without_worker=True,
    )
    run = tool.functions["run_shell_command"]

    inherited = await run(
        [
            bash,
            "-c",
            'printf "%s\\n" "${VIRTUAL_ENV-unset}" "${UV_PROJECT_ENVIRONMENT-unset}" "${UV_ACTIVE-unset}" "$PATH"',
        ],
    )
    activated = await run([bash, "-c", ". .venv/bin/activate && python -c 'import sys; print(sys.prefix)'"])

    assert activated == str(worktree_venv)
    assert inherited == f"unset\nunset\nunset\n{system_path}"


@pytest.mark.asyncio
async def test_agent_shell_resolves_relative_path_from_command_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative PATH entry can select the worktree venv without exposing the service venv."""
    bash = shutil.which("bash")
    assert bash is not None
    worktree = tmp_path / "worktree"
    worktree_venv = worktree / ".venv"
    venv.EnvBuilder(symlinks=True).create(worktree_venv)
    service_env = _activate_service_venv(tmp_path, monkeypatch)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".venv").symlink_to(service_env["VIRTUAL_ENV"], target_is_directory=True)
    monkeypatch.chdir(checkout)
    runtime_paths = _runtime_paths(tmp_path, service_env)
    forwarded = build_execution_tool_env(
        "shell",
        runtime_paths,
        shell_process_env=service_env | {"PATH": f".venv/bin{os.pathsep}{service_env['PATH']}"},
    )
    assert forwarded["PATH"] == f".venv/bin{os.pathsep}{os.defpath}"
    tool = shell_tools()(
        runtime_paths=runtime_paths,
        base_dir=checkout,
        shell_path_prepend=".venv/bin",
        allow_without_worker=True,
    )
    run = tool.functions["run_shell_command"]

    # Python may report a relative sys.prefix when discovered via a relative PATH entry.
    print_prefix = "python -Wignore -c 'import os, sys; print(os.path.abspath(sys.prefix))'"
    assert await run([bash, "-c", print_prefix], workdir=str(worktree)) == str(worktree_venv)
    assert await run([bash, "-c", 'printf "%s" "$PATH"']) == os.defpath


def test_worker_shell_discovers_cli_without_service_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker with no CLI grant can still find the runner's CLI entry points by name."""
    interpreter = sys.executable
    service_env = _activate_service_venv(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "executable", interpreter)  # Let the launcher actually run.
    worker = local_worker_state_paths_for_root(tmp_path / "worker")
    worker.workspace.mkdir(parents=True)
    process_env = sandbox_exec.worker_subprocess_env(worker)
    runtime_paths = sandbox_exec.tool_runtime_paths_with_request_env(
        _runtime_paths(tmp_path, service_env),
        process_env,
        include_base_execution_env=False,
    )
    tool = shell_tools()(
        runtime_paths=runtime_paths,
        base_dir=worker.workspace,
        allow_without_worker=True,
        in_sandbox_request=True,
    )
    launch, _timeout = tool.command_launch(["mindroom-agent", "--help"], process_environ=process_env)

    assert str(Path(service_env["VIRTUAL_ENV"]) / "bin") not in launch.env["PATH"].split(os.pathsep)
    assert launch.env["VIRTUAL_ENV"] == str(worker.venv_dir)
    launcher_bin = runtime_paths.storage_root / "agent_cli_bin"
    for command in ("mindroom-agent", "apply_patch"):
        assert shutil.which(command, path=launch.env["PATH"]) == str(launcher_bin / command)
        assert " -P -s -c " in (launcher_bin / command).read_text(encoding="utf-8")
    result = subprocess.run(launch.argv, cwd=launch.cwd, env=launch.env, capture_output=True, text=True, check=True)
    assert "mindroom-agent" in result.stdout


@pytest.mark.asyncio
@pytest.mark.parametrize("workdir", [None, "build", "absolute", "~"])
async def test_worker_shell_falls_back_to_system_path_before_installing_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workdir: str | None,
) -> None:
    """Ordinary and streaming launches agree on cwd, env, and argv after PATH fallback.

    Ordinary launcher installation stays off the event loop.
    """
    # NixOS does not have bash in /bin or /usr/bin.
    if shutil.which("bash", path=os.defpath) is None:
        bash = shutil.which("bash")
        assert bash is not None
        monkeypatch.setattr(os, "defpath", f"{os.defpath}{os.pathsep}{Path(bash).parent}")
    service_env = _activate_service_venv(tmp_path, monkeypatch)
    ensure_launcher = agent_cli_launchers._ensure_launcher
    launcher_threads = []

    def record_launcher_thread(bin_dir: Path, name: str, script: str) -> None:
        launcher_threads.append(threading.get_ident())
        ensure_launcher(bin_dir, name, script)

    monkeypatch.setattr(agent_cli_launchers, "_ensure_launcher", record_launcher_thread)
    build = tmp_path / "build"
    build.mkdir()
    (build / "service-venv").symlink_to(service_env["VIRTUAL_ENV"], target_is_directory=True)
    if workdir == "absolute":
        workdir = str(build)
    runtime_paths = _runtime_paths(tmp_path, service_env | {"PATH": "service-venv/bin", "HOME": str(build)})
    tool = shell_tools()(
        runtime_paths=runtime_paths,
        base_dir=tmp_path,
        allow_without_worker=True,
        in_sandbox_request=True,
    )

    args = ["bash", "--noprofile", "-lc", 'shopt -q login_shell && printf "%s" "$PATH"']
    exports = {"SCRATCH_EXPORT": "explicit"}
    with (
        collected_tool_environment(ToolEnvironment(scratch_exports=exports)),
        patch.object(shell, "run_foreground", wraps=run_foreground) as runner,
    ):
        result = await tool.functions["run_shell_command"](args, workdir=workdir)
        assert launcher_threads
        assert threading.get_ident() not in launcher_threads
        launch, _ = tool.command_launch(args, workdir=workdir, process_environ=None)

    called = runner.await_args.kwargs
    assert launch.cwd == called["cwd"] == str((tmp_path if workdir is None else build).resolve())
    assert launch.env == called["env"]
    assert launch.argv == tuple(called["argv"])
    assert launch.env["SCRATCH_EXPORT"] == exports["SCRATCH_EXPORT"]
    assert launch.env["_MINDROOM_LOGIN_PATH"] == launch.env["PATH"] == result
    assert result == f"{os.defpath}{os.pathsep}{runtime_paths.storage_root / 'agent_cli_bin'}"


@pytest.mark.parametrize("source", ["call", "workspace-hook"])
def test_worker_shell_keeps_explicit_uv_overrides(
    tmp_path: Path,
    service_env: dict[str, str],
    source: str,
) -> None:
    """A dispatch snapshot includes explicit overlays; its UV settings are not ambient."""
    worker = local_worker_state_paths_for_root(tmp_path / "worker")
    worker.workspace.mkdir(parents=True)
    uv = {"UV_PROJECT_ENVIRONMENT": ".other-venv", "UV_ACTIVE": "explicit"}
    process_env = sandbox_exec.worker_subprocess_env(worker) | uv
    runtime_paths = sandbox_exec.tool_runtime_paths_with_request_env(
        _runtime_paths(tmp_path, service_env),
        process_env,
        include_base_execution_env=False,
        trusted_env_overlay=uv if source == "workspace-hook" else None,
    )
    tool = shell_tools()(
        runtime_paths=runtime_paths,
        base_dir=worker.workspace,
        allow_without_worker=True,
        in_sandbox_request=True,
    )
    with collected_tool_environment(ToolEnvironment(values=uv if source == "call" else {})):
        launch, _timeout = tool.command_launch(["uv", "run", "python"], process_environ=process_env)

    assert {name: launch.env.get(name) for name in uv} == uv


@pytest.mark.asyncio
async def test_exhausted_service_path_does_not_search_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing the only PATH directory must not enable command discovery in the working directory."""
    bash = shutil.which("bash")
    assert bash is not None
    service_env = _activate_service_venv(tmp_path, monkeypatch)
    service_env["PATH"] = str(Path(service_env["VIRTUAL_ENV"]) / "bin")
    monkeypatch.setenv("PATH", service_env["PATH"])
    program = tmp_path / "mindroom-path-probe"
    program.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    program.chmod(0o700)
    tool = shell_tools()(
        runtime_paths=_runtime_paths(tmp_path, service_env),
        base_dir=tmp_path,
        allow_without_worker=True,
    )

    result = await tool.functions["run_shell_command"](
        [bash, "-c", f'{program.name} 2>/dev/null && printf found || printf "not found"'],
    )
    assert result == "not found"


def test_path_scrub_keeps_intentionally_empty_path_entries(service_env: dict[str, str]) -> None:
    """An empty entry left by the caller is different from having no entries left after filtering."""
    service_bin = Path(service_env["VIRTUAL_ENV"]) / "bin"
    assert scrub_active_service_venv_path("") == ""
    assert scrub_active_service_venv_path(f"{service_bin}{os.pathsep}") == ""


def test_path_scrub_skips_bin_stats_for_lexical_matches_and_relative_prepends(
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """Neither an exact match nor a relative prepend without a cwd needs an inode lookup."""
    prepends = ("worktree/bin", str(Path(service_env["VIRTUAL_ENV"]) / "bin"))

    def unexpected_bin_ids(_bins: set[Path]) -> None:
        pytest.fail("Unexpected inode lookup for a short-circuited PATH entry")

    monkeypatch.setattr(runtime_env_policy, "_venv_bin_ids", unexpected_bin_ids)
    assert runtime_env_policy.scrub_active_service_venv_path_prepends(prepends) == ("worktree/bin",)


def test_path_scrub_uses_case_normalized_lexical_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """On case-insensitive paths, drop the service spelling without also dropping its external target."""
    service = Path(service_env["VIRTUAL_ENV"])
    external_bin = tmp_path / "external-bin"
    external_bin.mkdir()
    (service / "Scripts").symlink_to(external_bin, target_is_directory=True)
    monkeypatch.setattr(os.path, "normcase", str.lower)

    path = os.pathsep.join(map(str, (service / "SCRIPTS", external_bin)))
    assert scrub_active_service_venv_path(path) == str(external_bin)


def test_path_scrub_stats_existing_entries_without_resolving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """Keep existing non-service directories without resolving them and drop live service aliases."""
    other_bin = tmp_path / "other-bin"
    other_bin.mkdir()
    alias = tmp_path / "bin-link"
    alias.symlink_to(Path(service_env["VIRTUAL_ENV"]) / "bin", target_is_directory=True)
    resolve = Path.resolve

    def check_resolve(path: Path, *, strict: bool = False) -> Path:
        assert path not in (other_bin, alias)
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", check_resolve)
    assert scrub_active_service_venv_path(os.pathsep.join((other_bin.name, alias.name)), cwd=tmp_path) == other_bin.name


def test_path_scrub_drops_alias_to_missing_service_bin(tmp_path: Path, service_env: dict[str, str]) -> None:
    """A dangling alias to a service bin is filtered even before the target is created."""
    alias = tmp_path / "scripts-link"
    alias.symlink_to(Path(service_env["VIRTUAL_ENV"]) / "Scripts", target_is_directory=True)
    assert scrub_active_service_venv_path(os.pathsep.join((alias.name, "other")), cwd=tmp_path) == "other"


def test_path_scrub_follows_symlinks_before_parent_segments(tmp_path: Path, service_env: dict[str, str]) -> None:
    """A parent segment after a symlink is relative to its target, not its lexical parent."""
    child = Path(service_env["VIRTUAL_ENV"]) / "child"
    child.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(child, target_is_directory=True)
    assert scrub_active_service_venv_path(str(alias / ".." / "bin")) == os.defpath


def test_path_scrub_resolves_parent_segments_through_missing_dirs(tmp_path: Path, service_env: dict[str, str]) -> None:
    """A failed stat does not hide an existing service bin from the resolution fallback."""
    alias = tmp_path / "venv-link"
    alias.symlink_to(service_env["VIRTUAL_ENV"], target_is_directory=True)
    assert scrub_active_service_venv_path(str(alias / "missing" / ".." / "bin")) == os.defpath


def test_path_scrub_rechecks_retargeted_aliases(tmp_path: Path, service_env: dict[str, str]) -> None:
    """Identical PATH text can name a different directory after a symlink changes."""
    alias = tmp_path / "bin-link"
    path = os.pathsep.join((alias.name, alias.name))
    assert scrub_active_service_venv_path(path, cwd=tmp_path) == path
    alias.symlink_to(Path(service_env["VIRTUAL_ENV"]) / "bin", target_is_directory=True)
    assert scrub_active_service_venv_path(path, cwd=tmp_path) == os.defpath
    alias.unlink()
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert scrub_active_service_venv_path(path, cwd=tmp_path) == path


def test_path_scrub_rechecks_retargeted_executable_parent(service_env: dict[str, str]) -> None:
    """The running interpreter's path strings can stay fixed while its bin symlink changes."""
    service = Path(service_env["VIRTUAL_ENV"])
    service_bin = service / "bin"
    first, second = service / "first-bin", service / "second-bin"
    first.mkdir()
    second.mkdir()
    service_bin.rmdir()
    service_bin.symlink_to(first, target_is_directory=True)

    path = os.pathsep.join(map(str, (first, second)))
    assert scrub_active_service_venv_path(path) == str(second)

    service_bin.unlink()
    service_bin.symlink_to(second, target_is_directory=True)
    assert scrub_active_service_venv_path(path) == str(first)


def test_path_scrub_rechecks_retargeted_service_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """The venv root can also move when the executable's path goes through an installation alias."""
    first, second = Path(service_env["VIRTUAL_ENV"]), tmp_path / "next-venv"
    (second / "bin").mkdir(parents=True)
    alias = tmp_path / "venv-link"
    alias.symlink_to(first, target_is_directory=True)
    monkeypatch.setattr(sys, "prefix", str(alias))
    monkeypatch.setattr(sys, "executable", str(alias / "bin" / "python"))

    path = os.pathsep.join(map(str, (first / "bin", second / "bin")))
    assert scrub_active_service_venv_path(path) == str(second / "bin")

    alias.unlink()
    alias.symlink_to(second, target_is_directory=True)
    assert scrub_active_service_venv_path(path) == str(first / "bin")


def test_shell_scrubs_service_aliases_but_not_base_bins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """Recognize service paths by either spelling without following its Python into the base bin directory."""
    service = Path(service_env["VIRTUAL_ENV"])
    prefix_alias = tmp_path / "service-link"
    prefix_alias.symlink_to(service, target_is_directory=True)
    bin_alias = tmp_path / "bin-link"
    bin_alias.symlink_to(service / "bin", target_is_directory=True)
    base_bin, commands = tmp_path / "base-python" / "bin", service / "commands"
    base_bin.mkdir(parents=True)
    commands.mkdir()
    (base_bin / "python").touch()
    (service / "Scripts").symlink_to(base_bin, target_is_directory=True)
    (commands / "python").symlink_to(base_bin / "python")
    monkeypatch.setattr(sys, "prefix", str(prefix_alias))
    monkeypatch.setattr(sys, "executable", str(prefix_alias / "commands" / "python"))
    worktree = tmp_path / "worktree" / ".venv"
    path = (prefix_alias / "bin", bin_alias, base_bin, service / "Scripts", worktree / "bin", commands)
    env = shell_subprocess_env(
        {},
        call_environment=ToolEnvironment(
            values={
                **service_env,
                "VIRTUAL_ENV": str(prefix_alias / "lib"),
                "UV_PROJECT_ENVIRONMENT": str(bin_alias),
                "UV_ACTIVE": "explicit",
                "PYTHONHOME": os.pathsep.join((str(worktree), str(prefix_alias / "lib"))),
                "PYTHONPATH": os.pathsep.join((str(worktree / "lib"), str(prefix_alias / "lib"))),
                "PATH": os.pathsep.join(map(str, path)),
            },
        ),
    )

    assert {name: env[name] for name in _PYTHON_ENV if name != "PYTHONPATH" and name in env} == {}
    assert env["PYTHONPATH"] == str(worktree / "lib")
    assert env["PATH"].split(os.pathsep) == [str(base_bin), str(worktree / "bin")]


@pytest.mark.parametrize("sandbox", [False, True])
def test_explicit_nonservice_venv_survives_only_outside_sandbox(
    tmp_path: Path,
    service_env: dict[str, str],
    sandbox: bool,
) -> None:
    """A command can select another venv explicitly unless sandbox Python settings are reserved."""
    worktree_venv = str(tmp_path / "worktree" / ".venv")
    explicit = dict.fromkeys(_PYTHON_ENV, worktree_venv) | {"UV_ACTIVE": "explicit"}
    env = shell_subprocess_env(
        explicit,
        call_environment=ToolEnvironment(),
        process_environ=service_env,
        sandbox=sandbox,
    )

    assert {name: env[name] for name in _PYTHON_ENV if name in env} == ({} if sandbox else explicit)
    assert env["PATH"] == os.defpath


def test_equal_resolved_prefixes_do_not_identify_a_service_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service_env: dict[str, str],
) -> None:
    """An inherited VIRTUAL_ENV is not proof the current Python runs from that venv."""
    base_prefix = tmp_path / "base-link"
    base_prefix.symlink_to(sys.prefix, target_is_directory=True)
    monkeypatch.setattr(sys, "base_prefix", str(base_prefix))
    inherited = service_env | {"UV_PROJECT_ENVIRONMENT": ".venv"}
    passed = shell_extra_env_values(extra_env_passthrough="*", process_env=inherited)
    env = shell_subprocess_env(passed, call_environment=ToolEnvironment(), process_environ=inherited)

    expected = {name: value for name, value in service_env.items() if not name.startswith("UV_")}
    assert {name: env[name] for name in service_env if name in env} == expected
