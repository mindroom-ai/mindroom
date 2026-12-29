"""Policy and resource ownership for a single OS-sandboxed shell launch."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from mindroom.constants import runtime_env_path, secret_path_env_names
from mindroom.path_confinement import read_regular_file_within_root
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV, shell_path_prepend_entries
from mindroom.shell import _bwrap, _seatbelt
from mindroom.shell.environment import (
    SANDBOX_CA_FILE_ENV,
    SANDBOX_LOADER_ENV,
    sandbox_broker_environment,
    sandbox_command_environment,
    sandbox_home_environment,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.shared_directories.tool_roots import SharedDirectoryRoot

__all__ = [
    "LocalSandboxError",
    "LocalSandboxMode",
    "LocalSandboxNetwork",
    "LocalSandboxPolicy",
    "PreparedLocalSandbox",
    "local_sandbox_launch_settings",
    "prepare_local_sandbox",
]

LocalSandboxMode = Literal["off", "read_only", "workspace_write"]
LocalSandboxNetwork = Literal["off", "broker_only", "full"]


class LocalSandboxError(RuntimeError):
    """A command could not start with the requested local isolation."""


@dataclass(frozen=True, kw_only=True)
class LocalSandboxPolicy:
    """The operator's mounts and environment restrictions, not values from command arguments.

    Workspace and workdir roots are the canonical paths pinned when the toolkit was built.
    """

    mode: LocalSandboxMode
    network: LocalSandboxNetwork
    workspace: Path
    host_home: Path
    storage_root: Path
    config_dir: Path
    workdir_root: Path | None = None
    shared_roots: tuple[tuple[Path, bool], ...] = ()
    saved_output_dir: Path | None = None
    deny_paths: tuple[Path, ...] = ()
    broker_env: Mapping[str, str] | None = None
    directory_sandbox: Path | None = None  # Caller's workspace, for the hidden-tree exception and private HOME.
    uv_python_dir: Path | None = None


@dataclass(frozen=True)
class PreparedLocalSandbox:
    """The OS launch and its idempotent resource cleanup, transferred with process ownership."""

    argv: list[str]
    env: dict[str, str]
    cwd: str | None
    cleanup: Callable[[], None]
    pass_fds: tuple[int, ...] = ()


def _reopenable_roots(policy: LocalSandboxPolicy) -> tuple[Path, ...]:
    """Hide these whole trees except for authorized leaves strictly below them."""
    return (
        policy.storage_root,
        policy.config_dir,
        policy.storage_root / "private_instances",
        policy.host_home / ".mindroom",
        policy.host_home / ".mindroom-chat",
        policy.host_home / ".config",
    )


def _host_secret_paths(home: Path) -> tuple[Path, ...]:
    return tuple(
        home / name
        for name in (
            ".ssh",
            ".aws",
            ".gnupg",
            ".kube",
            ".docker",
            ".netrc",
            ".pypirc",
            ".npmrc",
            ".git-credentials",
            "Library/Keychains",
        )
    )


def _canonical_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(path.resolve() for path in paths))


def _path_is_within(child: Path, parent: Path) -> bool:
    """Check canonical ancestry, including different spellings on a case-insensitive volume."""
    if child.is_relative_to(parent):
        return True
    if parent.exists():
        for candidate in (child, *child.parents):
            with suppress(FileNotFoundError, NotADirectoryError):
                if candidate.samefile(parent):
                    return True
    return False


def _sensitive_paths(policy: LocalSandboxPolicy) -> tuple[Path, ...]:
    return _canonical_paths(
        (
            *_host_secret_paths(policy.host_home),
            policy.config_dir / ".env",
            policy.config_dir / "config.yaml",
            *(
                policy.storage_root / name
                for name in (
                    "agent_state",
                    "tracking",
                    "credentials",
                    "egress_broker",
                    "control_state",
                    "sessions",
                    "encryption_keys",
                    "oauth_state",
                    "private_oauth",
                    "browser-profiles",
                    "primary_runtime_scoped_credentials",
                )
            ),
            *(
                path
                for directory in (policy.storage_root / "agents", policy.storage_root / "private_instances")
                if directory.is_dir()
                for path in directory.iterdir()
                if not _path_is_within(policy.workspace, path.resolve())
            ),
            *policy.deny_paths,
        ),
    )


def _runtime_secret_files(paths: RuntimePaths) -> tuple[Path, ...]:
    # Protect both runtime layers, even when one shadows the other, but leave public trust bundles alone.
    names = sorted(secret_path_env_names(paths) - SANDBOX_CA_FILE_ENV - {"NIX_SSL_CERT_FILE"})
    files: list[Path] = []
    for layer in (replace(paths, env_file_values={}), replace(paths, process_env={})):
        for name in names:
            if (value := layer.env_value(name)) is not None:
                path = paths.config_dir / Path(value).expanduser()
                if not (target := path.resolve()).exists() or target.is_file():
                    files.extend((Path(os.path.normpath(path)), path.parent.resolve() / path.name, target))
    return tuple(dict.fromkeys(files))


def local_sandbox_launch_settings(
    paths: RuntimePaths,
    *,
    mode: LocalSandboxMode,
    network: LocalSandboxNetwork,
    workspace: Path | None,
    workdir_root: Path | None = None,
    shared_roots: Iterable[SharedDirectoryRoot] = (),
    broker_env: Mapping[str, str] | None = None,
    extra_env_passthrough: str | None = None,
    shell_path_prepend: str | None = None,
    directory_sandbox: Path | None = None,
) -> tuple[LocalSandboxPolicy, dict[str, str]]:
    """Build sandbox settings from runtime paths and the tool call's trusted grants."""
    if workspace is None:
        msg = "The local shell sandbox needs an agent workspace."
        raise LocalSandboxError(msg)
    shares, saved_output_dir = [], None
    for root in shared_roots:
        if root.workspace_child:
            saved_output_dir = root.path
        else:
            shares.append((root.path, root.writable))
    deny = (paths.config_path, paths.env_path, *_runtime_secret_files(paths))
    if paths.control_state_root is not None:
        deny = (*deny, paths.control_state_root)
    host_home = Path(paths.process_env.get("HOME") or Path.home())
    uv_python_dir = Path(paths.process_env.get("UV_PYTHON_INSTALL_DIR", ""))
    if uv_python_dir.is_relative_to("~"):
        uv_python_dir = host_home / uv_python_dir.relative_to("~")
    if not uv_python_dir.is_absolute():
        xdg_data_home = Path(paths.process_env.get("XDG_DATA_HOME", ""))
        uv_python_dir = (
            xdg_data_home / "uv/python" if xdg_data_home.is_absolute() else host_home / ".local/share/uv/python"
        )
    policy = LocalSandboxPolicy(
        mode=mode,
        network=network,
        workspace=workspace,
        workdir_root=workdir_root,
        host_home=host_home,
        storage_root=paths.storage_root,
        config_dir=paths.config_dir,
        shared_roots=tuple(shares),
        saved_output_dir=saved_output_dir,
        deny_paths=deny,
        broker_env=broker_env if network != "off" else None,
        directory_sandbox=directory_sandbox,
        uv_python_dir=uv_python_dir,
    )
    hidden = _canonical_paths(_reopenable_roots(policy))
    session_root = runtime_env_path(paths, SESSION_STORAGE_PATH_ENV)
    # Existing hidden storage ancestors must still allow the authorized workspace below them.
    if session_root is not None and not any(
        _path_is_within(paths.storage_root, root)
        and _path_is_within(root, session_root)
        and _path_is_within(session_root, root)
        for root in hidden
    ):
        policy = replace(policy, deny_paths=(*deny, session_root))
    _granted_mounts(policy, hidden, _sensitive_paths(policy))
    return policy, sandbox_command_environment(
        paths.process_env,
        workspace=workspace,
        workspace_writable=mode == "workspace_write",
        full_network=network == "full",
        extra_env_passthrough=extra_env_passthrough,
        path_prepend=shell_path_prepend_entries(shell_path_prepend),
    )


def _probe_local_sandbox() -> tuple[str, bool]:
    """Return a launcher only if it can establish isolation on this host."""
    try:
        if sys.platform == "linux":
            return _bwrap.probe()
        if sys.platform == "darwin":
            return _seatbelt.probe(), False
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        msg = f"Local shell sandbox unavailable: {exc}"
        raise LocalSandboxError(msg) from exc
    msg = f"Local shell sandbox unavailable: unsupported platform {sys.platform!r}"
    raise LocalSandboxError(msg)


def _python_roots(policy: LocalSandboxPolicy) -> tuple[Path, ...]:
    prefixes = (Path(sys.prefix), Path(sys.base_prefix))
    if policy.directory_sandbox is None:
        return prefixes
    # A system Python's prefix can be /usr or /usr/local, not a dedicated runtime directory.
    leaves = (root / leaf for root in prefixes for leaf in ("bin", "lib", "lib64"))
    return (*leaves, policy.uv_python_dir or (policy.host_home / ".local/share/uv/python"))


def _granted_mounts(
    policy: LocalSandboxPolicy,
    hidden: tuple[Path, ...],
    sensitive: tuple[Path, ...],
) -> dict[Path, bool]:
    # Never depend on masking a secret inside a grant: the shell could move its containing directory.
    writable = policy.mode == "workspace_write"
    roots = [(policy.workspace, writable), *policy.shared_roots]
    if policy.workdir_root is not None:
        roots.append((policy.workdir_root, writable))
    # Canonical targets are masked, but a configured credential's symlink must not be writable either.
    protected = (*hidden, *sensitive, *policy.deny_paths, Path("/"), policy.host_home.resolve())
    if policy.directory_sandbox is not None:
        # A child that can replace a Python folder chooses what its next command mounts there.
        protected += tuple(path for root in _python_roots(policy) for path in (root, root.resolve()))
    mounts: dict[Path, bool] = {}
    for root, write in roots:
        path = root.resolve(strict=True)
        if path != root and (policy.directory_sandbox is not None or root in (policy.workspace, policy.workdir_root)):
            msg = "An authorized local shell sandbox root changed after toolkit construction."
            raise LocalSandboxError(msg)
        caller = policy.directory_sandbox
        parts = path.relative_to(caller).parts if caller is not None and path.is_relative_to(caller) else ()
        blocked_hidden = caller is not None and (not parts or any(p.startswith(".") and p != ".git" for p in parts))
        if (
            not path.is_dir()
            or any(_path_is_within(p, path) for p in protected)
            or any(_path_is_within(path, blocked) for blocked in sensitive)
            or (blocked_hidden and any(path.is_relative_to(p) for p in hidden))
        ):
            msg = f"Unsafe local shell sandbox root: {root}"
            raise LocalSandboxError(msg)
        mounts[path] = mounts.get(path, True) and write
    return mounts


def _linked_git_common(git: Path) -> Path | None:
    with suppress(OSError, ValueError, RuntimeError):
        pointer = read_regular_file_within_root(git.parent, git.name, max_bytes=8192).decode().strip()
        if pointer.startswith("gitdir:"):
            target = (git.parent / pointer.removeprefix("gitdir:").strip()).resolve(strict=True)
            common = target.parent.parent
            if target.parent.name == "worktrees" and not git.is_relative_to(common):
                back = read_regular_file_within_root(target, "gitdir", max_bytes=8192).decode().strip()
                if (target / back).resolve(strict=True) == git:
                    return common
    return None


def _directory_git_binds(policy: LocalSandboxPolicy, stage: Path) -> dict[Path, Path]:
    git = policy.workspace / ".git"
    if git.is_symlink():
        msg = "Local sandbox refuses a symlink at .git."
        raise LocalSandboxError(msg)
    binds = {git: git} if git.is_file() or git.is_dir() else {}
    git_root = git if git.is_dir() else None
    if git.is_file() and (common := _linked_git_common(git)) is not None:
        with suppress(LocalSandboxError):
            _granted_mounts(
                replace(policy, shared_roots=((common, False),)),
                _canonical_paths(_reopenable_roots(policy)),
                _sensitive_paths(policy),
            )
            binds[common] = common
            git_root = common
    if git_root is None:
        return binds
    worktrees = git_root / "worktrees"
    empty_file, empty_dir = stage / "empty-git-file", stage / "empty-git-dir"
    empty_file.touch()
    empty_dir.mkdir()
    for root in (git_root, *(worktrees.iterdir() if worktrees.is_dir() else ())):
        for path in (root / name for name in ("config", "config.worktree", "modules")):
            if root.is_symlink() or path.is_symlink():
                msg = "Local sandbox refuses symlinked Git configuration."
                raise LocalSandboxError(msg)
            if path.is_file() or path.is_dir():
                binds[path] = empty_dir if path.is_dir() else empty_file
    return binds


def _mounts(
    policy: LocalSandboxPolicy,
    cwd: str | None,
    hidden: tuple[Path, ...],
    sensitive: tuple[Path, ...],
) -> tuple[Path, list[tuple[Path, bool]]]:
    mounts = _granted_mounts(policy, hidden, sensitive)
    workspace = policy.workspace
    workdir = Path(cwd or workspace).resolve(strict=True)
    if not workdir.is_dir() or not any(_path_is_within(workdir, root) for root in mounts):
        msg = "Local sandbox workdir must be inside the workspace, thread workdir, or a shared directory"
        raise LocalSandboxError(msg)
    if policy.saved_output_dir is not None:
        with suppress(OSError, RuntimeError):
            saved = policy.saved_output_dir.resolve(strict=True)
            if saved != workspace and saved.is_relative_to(workspace) and saved.is_dir():
                mounts[saved] = False
    # Keep the runtime interpreter available for the Linux broker relay.
    for root in _python_roots(policy):
        path = root.resolve()
        if (
            root.is_absolute()
            and path.is_dir()
            and not _path_is_within(policy.host_home.resolve(), path)
            and not any(_path_is_within(path, p) or _path_is_within(p, path) for p in (*hidden, *sensitive))
        ):
            mounts[path] = False
    # An overlapping declaration must not upgrade a read-only mount.
    return workdir, [
        (path, write and not any(_path_is_within(path, p) for p, w in mounts.items() if not w))
        for path, write in sorted(mounts.items())
    ]


def _broker_endpoint(env: Mapping[str, str]) -> tuple[str, int]:
    try:
        proxy = urlsplit(env.get("HTTPS_PROXY", ""))
        port = proxy.port
        if (
            proxy.scheme in {"http", "https"}
            and proxy.hostname in {"localhost", "127.0.0.1", "::1"}
            and port
            and proxy.path in {"", "/"}
            and not proxy.query
            and not proxy.fragment
        ):
            return "::1" if proxy.hostname == "::1" else "127.0.0.1", port
    except ValueError:
        pass  # Do not include a malformed proxy URL (it can contain a broker token) in the error.
    msg = (
        "Local shell sandbox broker_only needs a running loopback egress broker and the agent's egress_credentials tool"
    )
    raise LocalSandboxError(msg)


def _stage_certs(policy: LocalSandboxPolicy, stage: Path, env: dict[str, str]) -> tuple[Path, ...]:
    ca_dir = "primary_ca" if policy.directory_sandbox is None else "local_child_ca"
    ca_root = policy.storage_root.resolve() / "egress_broker" / ca_dir
    copied: dict[Path, Path] = {}
    for name in sorted(SANDBOX_CA_FILE_ENV & (policy.broker_env or {}).keys()):
        path = Path(env[name]).resolve(strict=True)
        if path.parent != ca_root or not path.is_file():
            msg = f"Local shell sandbox broker CA must be a public file in egress_broker/{ca_dir}"
            raise LocalSandboxError(msg)
        if path not in copied:
            copied[path] = stage / f"ca-{len(copied)}.pem"
            shutil.copyfile(path, copied[path])
        env[name] = str(copied[path])
    return tuple(copied.values())


def prepare_local_sandbox(
    policy: LocalSandboxPolicy,
    argv: list[str],
    env: dict[str, str],
    cwd: str | None,
) -> PreparedLocalSandbox:
    """Prepare the requested launcher and transfer cleanup only when setup succeeds."""
    fds: tuple[int, ...] = ()
    with ExitStack() as resources:
        try:
            hidden = _canonical_paths(_reopenable_roots(policy))
            sensitive = _sensitive_paths(policy)
            cwd_path, mounts = _mounts(policy, cwd, hidden, sensitive)
            launcher = _probe_local_sandbox()
            linux = sys.platform == "linux"
            stage = Path(
                resources.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix="mindroom-sbx-",
                        dir="/tmp" if linux else None,  # noqa: S108 - mkdtemp creates a private directory.
                    ),
                ),
            ).resolve()
            if any(stage.is_relative_to(path) for path, _ in mounts):
                msg = "Local sandbox private temporary storage overlaps a mounted root"
                raise LocalSandboxError(msg)  # noqa: TRY301 - ExitStack cleans the overlapping stage.
            temp = stage / "tmp"
            env = dict(env)
            private_home = policy.directory_sandbox is not None or policy.mode == "read_only"
            env.update(sandbox_home_environment(temp if private_home else policy.workspace))
            env.update(
                MINDROOM_AGENT_WORKSPACE=str(policy.workspace),
                TMPDIR=str(temp),
                TMP=str(temp),
                TEMP=str(temp),
            )
            certs = ()
            if policy.network != "off" and policy.broker_env:
                env.update(sandbox_broker_environment(policy.broker_env))
                certs = _stage_certs(policy, stage, env)
            endpoint = _broker_endpoint(env if policy.broker_env else {}) if policy.network == "broker_only" else None
            if linux:
                broker_socket = None
                if endpoint is not None:
                    broker_socket = stage / "broker.sock"
                    resources.callback(_bwrap.broker_relay(broker_socket, endpoint))
                loader_env = {name: env.pop(name) for name in SANDBOX_LOADER_ENV if name in env}
                git_binds = _directory_git_binds(policy, stage) if policy.directory_sandbox is not None else None
                argv, fds = _bwrap.command(
                    launcher,
                    argv,
                    cwd=cwd_path,
                    mounts=mounts,
                    hidden=hidden,
                    deny=sensitive,
                    stage=stage,
                    temp=temp,
                    network=policy.network,
                    certs=certs,
                    broker_socket=broker_socket,
                    interpreter=str(Path(sys.executable).resolve()),
                    loader_env=loader_env,
                    extra_binds=git_binds,
                    pin_sources=resources if git_binds is not None else None,
                )
            else:
                temp.mkdir(mode=0o700)
                profile = _seatbelt.profile(
                    mounts=mounts,
                    hidden=hidden,
                    deny=sensitive,
                    temp=temp,
                    network=policy.network,
                    certs=certs,
                    broker_port=endpoint[1] if endpoint else None,
                )
                argv = [launcher[0], "-p", profile, "--", *argv]
        except LocalSandboxError:
            raise
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            msg = f"Local shell sandbox: {exc}"
            raise LocalSandboxError(msg) from exc
        return PreparedLocalSandbox(argv, env, None if linux else str(cwd_path), resources.pop_all().close, fds)
