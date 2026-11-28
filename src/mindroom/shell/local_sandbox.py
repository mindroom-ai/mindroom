"""Policy and resource ownership for a single OS-sandboxed shell launch."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from mindroom.constants import shell_extra_env_values, subprocess_path_with_prepends, workspace_home_identity_env
from mindroom.runtime_env_policy import SHELL_NON_INTERACTIVE_ENV_DEFAULTS
from mindroom.shell import _bwrap, _seatbelt
from mindroom.vendor_telemetry import vendor_telemetry_env_values

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

LocalSandboxMode = Literal["off", "read_only", "workspace_write"]
LocalSandboxNetwork = Literal["off", "broker_only", "full"]

_SYSTEM_ENV = frozenset(
    [
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "SHELL",
        "USER",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "NIX_LD",
        "NIX_LD_LIBRARY_PATH",
    ],
)
_LOADER_ENV = ("LD_LIBRARY_PATH", "NIX_LD", "NIX_LD_LIBRARY_PATH")
CA_FILE_ENV = frozenset(
    ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO", "NODE_EXTRA_CA_CERTS"],
)
_CA_ENV = CA_FILE_ENV | {"SSL_CERT_DIR"}
_RESERVED_ENV = (
    _SYSTEM_ENV
    | _CA_ENV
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


class LocalSandboxError(RuntimeError):
    """A command could not start with the requested local isolation."""


@dataclass(frozen=True, kw_only=True)
class LocalSandboxPolicy:
    """The operator's mounts and environment restrictions, not values from command arguments."""

    mode: LocalSandboxMode
    network: LocalSandboxNetwork
    workspace: Path
    host_home: Path
    storage_root: Path
    config_dir: Path
    workdir_root: Path | None = None
    shared_roots: tuple[tuple[Path, bool], ...] = ()
    extra_ro_paths: tuple[Path, ...] = ()
    deny_paths: tuple[Path, ...] = ()
    broker_env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class PreparedLocalSandbox:
    """The OS launch and its idempotent resource cleanup, transferred with process ownership."""

    argv: list[str]
    env: dict[str, str]
    cwd: str | None
    cleanup: Callable[[], None]


def default_deny_paths(policy: LocalSandboxPolicy) -> tuple[Path, ...]:
    """Keep host secrets and other agents' data out of broader allowed mounts."""
    agents = policy.storage_root / "agents"
    return (
        *(
            policy.host_home / name
            for name in (
                ".ssh",
                ".aws",
                ".gnupg",
                ".config",
                ".kube",
                ".docker",
                ".netrc",
                ".pypirc",
                ".npmrc",
                ".git-credentials",
                ".mindroom-chat",
                ".mindroom",
                "Library/Keychains",
            )
        ),
        policy.config_dir / ".env",
        policy.config_dir / "config.yaml",
        *(
            policy.storage_root / name
            for name in (
                "credentials",
                "egress_broker",
                "control_state",
                "sessions",
                "private_instances",
            )
        ),
        *(
            (path for path in agents.iterdir() if not policy.workspace.resolve().is_relative_to(path.resolve()))
            if agents.is_dir()
            else ()
        ),
    )


_BROKER_ENV = CA_FILE_ENV | {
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


def local_sandbox_environment(
    process_env: Mapping[str, str],
    *,
    policy: LocalSandboxPolicy,
    extra_env_passthrough: str | None,
    path_prepend: tuple[str, ...],
) -> dict[str, str]:
    """Start from an allowlist, never from runtime .env, plugin, CLI grant, or temporary-secret values."""
    allowed = _SYSTEM_ENV | _CA_ENV if policy.network == "full" else _SYSTEM_ENV
    values = {name: value for name, value in process_env.items() if name in allowed}
    passed = shell_extra_env_values(extra_env_passthrough=extra_env_passthrough, process_env=process_env)
    values.update({name: value for name, value in passed.items() if _extra_env_allowed(name)})
    path = subprocess_path_with_prepends(values.get("PATH", os.defpath), prepend_entries=path_prepend) or os.defpath
    values["PATH"] = os.pathsep.join(
        str(Path(entry).resolve()) for entry in path.split(os.pathsep) if Path(entry).is_absolute()
    )
    if policy.mode == "workspace_write":
        values.update(_home_environment(policy.workspace))
    values["MINDROOM_AGENT_WORKSPACE"] = str(policy.workspace)
    return {**values, **SHELL_NON_INTERACTIVE_ENV_DEFAULTS, **vendor_telemetry_env_values()}


def _home_environment(home: Path) -> dict[str, str]:
    cache = home / ".cache"
    return {
        **workspace_home_identity_env(home),
        "XDG_CACHE_HOME": str(cache),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "UV_CACHE_DIR": str(cache / "uv"),
        "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
    }


def _probe_backend() -> tuple[str, bool]:
    if sys.platform == "linux":
        return _bwrap.probe()
    if sys.platform == "darwin":
        return _seatbelt.probe(), False
    msg = f"unsupported platform {sys.platform!r}"
    raise RuntimeError(msg)


def probe_local_sandbox() -> None:
    """Fail closed if the local sandbox cannot establish isolation on this host."""
    try:
        _probe_backend()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        msg = f"Local shell sandbox unavailable: {exc}"
        raise LocalSandboxError(msg) from exc


def _mounts(
    policy: LocalSandboxPolicy,
    cwd: str | None,
    env: Mapping[str, str],
    deny: tuple[Path, ...],
) -> tuple[Path, list[tuple[Path, bool]]]:
    writable = policy.mode == "workspace_write"
    workspace = policy.workspace.resolve()
    roots = [(workspace, writable), *policy.shared_roots]
    if policy.workdir_root is not None:
        roots.append((policy.workdir_root, writable))
    mounts: dict[Path, bool] = {}
    for root, write in roots:
        path = root.resolve(strict=True)
        if (
            not path.is_dir()
            or any(
                p.resolve().is_relative_to(path)
                for p in (
                    Path("/"),
                    policy.host_home,
                    policy.storage_root,
                    policy.config_dir,
                )
            )
            or any(path.is_relative_to(blocked) for blocked in deny)
        ):
            msg = f"Unsafe local shell sandbox root: {root}"
            raise LocalSandboxError(msg)
        mounts[path] = mounts.get(path, True) and write
    workdir = Path(cwd or workspace).resolve(strict=True)
    if (
        not workdir.is_dir()
        or not any(workdir.is_relative_to(root) for root in mounts)
        or any(workdir.is_relative_to(path) for path in deny)
    ):
        msg = "Local sandbox workdir must be inside the workspace, thread workdir, or a shared directory"
        raise LocalSandboxError(msg)
    for root in (
        *policy.extra_ro_paths,
        Path(sys.prefix),
        Path(sys.base_prefix),
        *((Path(env["VIRTUAL_ENV"]),) if env.get("VIRTUAL_ENV") else ()),
    ):
        path = root.resolve()
        if (
            root.is_absolute()
            and path.is_dir()
            and not any(path.is_relative_to(blocked) or blocked.is_relative_to(path) for blocked in deny)
            and not any(
                p.resolve().is_relative_to(path)
                for p in (Path("/"), policy.host_home, policy.storage_root, policy.config_dir)
            )
        ):
            mounts[path] = False
    # An overlapping declaration must not upgrade a read-only mount.
    return workdir, [
        (path, write and not any(path.is_relative_to(p) for p, w in mounts.items() if not w))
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
    primary_ca = policy.storage_root.resolve() / "egress_broker" / "primary_ca"
    copied: dict[Path, Path] = {}
    for name in sorted(CA_FILE_ENV & (policy.broker_env or {}).keys()):
        path = Path(env[name]).resolve(strict=True)
        if path.parent != primary_ca or not path.is_file():
            msg = "Local shell sandbox broker CA must be a public file in egress_broker/primary_ca"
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
    with ExitStack() as resources:
        try:
            launcher = _probe_backend()
            paths = (*default_deny_paths(policy), *policy.deny_paths)
            deny = tuple(dict.fromkeys((*paths, *(path.resolve() for path in paths))))
            cwd_path, mounts = _mounts(policy, cwd, env, deny)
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
            env.update(_home_environment(policy.workspace.resolve() if policy.mode == "workspace_write" else temp))
            env.update(
                MINDROOM_AGENT_WORKSPACE=str(policy.workspace.resolve()),
                TMPDIR=str(temp),
                TMP=str(temp),
                TEMP=str(temp),
            )
            certs = ()
            if policy.network != "off" and policy.broker_env:
                env.update(
                    {
                        name: value
                        for name, value in policy.broker_env.items()
                        if name in _BROKER_ENV or name.startswith("GIT_CONFIG_") or _extra_env_allowed(name)
                    },
                )
                certs = _stage_certs(policy, stage, env)
            endpoint = _broker_endpoint(env if policy.broker_env else {}) if policy.network == "broker_only" else None
            if linux:
                broker_socket = None
                if endpoint is not None:
                    broker_socket = stage / "broker.sock"
                    resources.callback(_bwrap.broker_relay(broker_socket, endpoint))
                loader_env = {name: env.pop(name) for name in _LOADER_ENV if name in env}
                argv = _bwrap.command(
                    launcher,
                    argv,
                    cwd=cwd_path,
                    mounts=mounts,
                    deny=deny,
                    stage=stage,
                    temp=temp,
                    network=policy.network,
                    certs=certs,
                    broker_socket=broker_socket,
                    interpreter=str(Path(sys.executable).resolve()),
                    loader_env=loader_env,
                )
            else:
                temp.mkdir(mode=0o700)
                profile = _seatbelt.profile(
                    mounts=mounts,
                    deny=deny,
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
        return PreparedLocalSandbox(argv, env, None if linux else str(cwd_path), resources.pop_all().close)
