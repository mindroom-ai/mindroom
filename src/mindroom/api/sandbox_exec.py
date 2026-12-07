"""Sandbox runner execution env and subprocess context helpers."""

from __future__ import annotations

import hashlib
import os
import secrets
import selectors
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindroom import constants
from mindroom.egress_broker.env import (
    apply_runner_ca_bundle,
)
from mindroom.path_confinement import resolve_path_within_root
from mindroom.runtime_env_policy import (
    KUBERNETES_POD_CPU_LIMIT_ENV,
    KUBERNETES_POD_LIMIT_ENV_NAMES,
    KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV,
    KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY,
    SANDBOX_RUNTIME_ENV_BY_KEY,
    SHARED_CREDENTIALS_PATH_ENV,
    is_trusted_tool_runtime_env_file_name,
    sandbox_runner_runtime_state_env,
    sandbox_subprocess_system_env,
    scrub_active_service_venv_env,
    strip_authenticated_proxy_env,
)
from mindroom.tool_system.worker_routing import worker_dir_name
from mindroom.vendor_telemetry import vendor_telemetry_env_values

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.workers.backends.local import LocalWorkerStatePaths

__all__ = [
    "WorkspaceEnvHookError",
    "generic_subprocess_env",
    "request_execution_env",
    "resolve_subprocess_worker_context",
    "resolve_workspace_env_hook_path",
    "runner_dedicated_worker_key",
    "runner_dedicated_worker_root",
    "runner_storage_root",
    "runner_subprocess_timeout_seconds",
    "runner_uses_dedicated_worker",
    "runner_uses_forkserver",
    "runner_uses_subprocess",
    "source_workspace_env_hook",
    "subprocess_env_for_request",
    "subprocess_worker_command",
    "tool_runtime_paths_with_request_env",
    "worker_resource_limit_env",
    "worker_subprocess_env",
    "worker_tmp_dir",
]

_DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 120.0
_TMPDIR_LINK_ROOT = Path("/tmp")  # noqa: S108
_WORKSPACE_ENV_HOOK_RELATIVE_PATH = Path(".mindroom") / "worker-env.sh"
_WORKSPACE_ENV_HOOK_TIMEOUT_SECONDS = 10.0
_WORKSPACE_ENV_HOOK_MAX_SCRIPT_BYTES = 64 * 1024
_WORKSPACE_ENV_HOOK_MAX_OUTPUT_BYTES = 256 * 1024
_WORKSPACE_ENV_HOOK_MAX_VALUE_BYTES = 32 * 1024
_WORKSPACE_ENV_HOOK_MAX_OVERLAY_BYTES = 128 * 1024
_KUBERNETES_STORAGE_SUBPATH_PREFIX_ENV = KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["storage_subpath_prefix"]
_DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX = "workers"
_WORKER_CPUS_ENV = "MINDROOM_WORKER_CPUS"
_WORKER_MEMORY_BYTES_ENV = "MINDROOM_WORKER_MEMORY_BYTES"
_DERIVED_WORKER_CPU_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "PYTEST_XDIST_AUTO_NUM_WORKERS",
    "PYTHON_CPU_COUNT",
)


def _runner_execution_mode(runtime_paths: RuntimePaths) -> str:
    """Return the configured sandbox runner execution mode."""
    return (
        runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["runner_execution_mode"], default="inprocess")
        .strip()
        .lower()
    )


def runner_uses_subprocess(runtime_paths: RuntimePaths) -> bool:
    """Return whether the runner should dispatch through a per-request child process."""
    return _runner_execution_mode(runtime_paths) in {"subprocess", "forkserver"}


def runner_uses_forkserver(runtime_paths: RuntimePaths) -> bool:
    """Return whether per-request children should fork from a warm template process."""
    return _runner_execution_mode(runtime_paths) == "forkserver"


def runner_subprocess_timeout_seconds(runtime_paths: RuntimePaths) -> float:
    """Return the bounded subprocess timeout for sandbox execution."""
    raw_timeout = runtime_paths.env_value(
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_subprocess_timeout_seconds"],
        default=str(_DEFAULT_SUBPROCESS_TIMEOUT_SECONDS),
    )
    try:
        timeout = float(raw_timeout)
    except ValueError:
        timeout = _DEFAULT_SUBPROCESS_TIMEOUT_SECONDS
    return max(1.0, timeout)


def runner_dedicated_worker_key(runtime_paths: RuntimePaths) -> str | None:
    """Return the pinned dedicated worker key when configured."""
    raw = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"])
    return None if raw is None else raw.strip()


def runner_dedicated_worker_root(runtime_paths: RuntimePaths) -> Path:
    """Return the dedicated worker root visible to this runner."""
    raw_root = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_root"])
    if raw_root is not None:
        return Path(raw_root.strip()).expanduser().resolve()
    return runtime_paths.storage_root.resolve()


def _shared_root_from_dedicated_worker_root(
    *,
    dedicated_root: Path,
    worker_key: str,
    storage_subpath_prefix: str,
) -> Path | None:
    """Recover the shared storage root from `<shared>/<prefix>/<worker-dir>`."""
    resolved_dedicated_root = dedicated_root.expanduser().resolve()
    if resolved_dedicated_root.name != worker_dir_name(worker_key):
        return None

    prefix_parts = tuple(Path(storage_subpath_prefix.strip("/")).parts)
    parent = resolved_dedicated_root.parent
    for expected_part in reversed(prefix_parts):
        if parent.name != expected_part:
            return None
        parent = parent.parent
    return parent.resolve()


def _runner_shared_storage_root(runtime_paths: RuntimePaths) -> Path | None:
    """Return the shared storage root for worker-visible agent paths."""
    shared_root = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["shared_storage_root"])
    if shared_root is not None:
        return Path(shared_root.strip()).expanduser().resolve()

    worker_key = runner_dedicated_worker_key(runtime_paths)
    if worker_key is None:
        return None

    storage_subpath_prefix = runtime_paths.env_value(
        _KUBERNETES_STORAGE_SUBPATH_PREFIX_ENV,
        default=_DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX,
    ).strip()
    return _shared_root_from_dedicated_worker_root(
        dedicated_root=runner_dedicated_worker_root(runtime_paths),
        worker_key=worker_key,
        storage_subpath_prefix=storage_subpath_prefix,
    )


def runner_storage_root(runtime_paths: RuntimePaths) -> Path:
    """Return the storage root used for worker path validation."""
    if shared_root := _runner_shared_storage_root(runtime_paths):
        return shared_root
    return runtime_paths.storage_root.resolve()


def runner_uses_dedicated_worker(runtime_paths: RuntimePaths) -> bool:
    """Return whether this runner is pinned to one dedicated worker."""
    return runner_dedicated_worker_key(runtime_paths) is not None


def request_execution_env(
    tool_name: str,
    execution_env: dict[str, str] | None,
    runtime_paths: RuntimePaths,
    *,
    extra_env_passthrough: str | None = None,
) -> dict[str, str]:
    """Return the effective runtime-scoped execution env for one request."""
    if tool_name not in constants.EXECUTION_ENV_TOOL_NAMES:
        return {}
    if execution_env:
        protected_env_names = _protected_dedicated_worker_execution_env_names(runtime_paths)
        if protected_env_names:
            # The primary's HOME is a host path; a dedicated worker keeps its own HOME until the
            # workspace HOME contract replaces it, so only the incoming request env drops it.
            protected_env_names |= {"HOME"}
        protected_env_names |= KUBERNETES_POD_LIMIT_ENV_NAMES
        env = {key: value for key, value in execution_env.items() if key not in protected_env_names}
        apply_runner_ca_bundle(env, Path(tempfile.gettempdir()) / "mindroom-egress-broker")
        return env
    shell_process_env = (
        runtime_paths.process_env
        if runner_uses_dedicated_worker(runtime_paths)
        else {**os.environ, **runtime_paths.process_env}
    )
    return constants.build_execution_tool_env(
        tool_name,
        runtime_paths,
        extra_env_passthrough=extra_env_passthrough,
        shell_process_env=shell_process_env,
    )


def _protected_dedicated_worker_execution_env_names(runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return execution env names that a dedicated worker must keep worker-local."""
    if not runner_uses_dedicated_worker(runtime_paths):
        return frozenset()

    control_paths = {"MINDROOM_CONFIG_PATH", "MINDROOM_STORAGE_PATH", SHARED_CREDENTIALS_PATH_ENV}
    return frozenset(control_paths) | constants.secret_path_env_names(runtime_paths)


def tool_runtime_paths_with_request_env(
    runtime_paths: RuntimePaths,
    execution_env: dict[str, str],
    *,
    include_base_execution_env: bool = True,
    trusted_env_overlay: Mapping[str, str] | None = None,
    sandbox: bool = False,
) -> RuntimePaths:
    """Return runtime paths overlaid with one tool-request env snapshot."""
    protected_env_names = _protected_dedicated_worker_execution_env_names(runtime_paths)
    overlay_env = {key: value for key, value in execution_env.items() if key not in protected_env_names}
    process_env = dict(constants.trusted_tool_runtime_env_values(runtime_paths)) if include_base_execution_env else {}
    process_env.update(sandbox_runner_runtime_state_env(runtime_paths.process_env))
    process_env.update(overlay_env)
    env_file_values = (
        {
            key: value
            for key, value in runtime_paths.env_file_values.items()
            if is_trusted_tool_runtime_env_file_name(key)
        }
        if include_base_execution_env
        else {}
    )
    if protected_env_names:
        process_env.update(
            {key: runtime_paths.process_env[key] for key in protected_env_names if key in runtime_paths.process_env},
        )
        env_file_values.update(
            {
                key: runtime_paths.env_file_values[key]
                for key in protected_env_names
                if key in runtime_paths.env_file_values
            },
        )
    env_file_values.update(overlay_env)
    if trusted_env_overlay:
        env_file_values.update(trusted_env_overlay)
        process_env.update(trusted_env_overlay)
    if sandbox:
        process_env = strip_authenticated_proxy_env(process_env)
        env_file_values = strip_authenticated_proxy_env(env_file_values)
    return constants.RuntimePaths(
        config_path=runtime_paths.config_path,
        config_dir=runtime_paths.config_dir,
        env_path=runtime_paths.env_path,
        storage_root=runtime_paths.storage_root,
        process_env=MappingProxyType(process_env),
        env_file_values=MappingProxyType(env_file_values),
    )


def _project_src_path() -> Path:
    """Return the repository `src/` root used in worker subprocesses."""
    return Path(__file__).resolve().parents[2]


def _current_runtime_site_packages() -> list[str]:
    """Return site-packages paths visible to the current Python runtime."""
    site_package_paths = list(site.getsitepackages())
    user_site = site.getusersitepackages()
    if isinstance(user_site, str):
        site_package_paths.append(user_site)

    discovered_paths: list[str] = []
    for path_text in site_package_paths:
        path = Path(path_text).expanduser()
        if path.is_dir():
            discovered_paths.append(str(path.resolve()))

    return list(dict.fromkeys(discovered_paths))


def generic_subprocess_env() -> dict[str, str]:
    """Build the baseline subprocess env for non-worker execution, starting from the forwarded host vars."""
    env = dict(sandbox_subprocess_system_env(os.environ))
    env.update(vendor_telemetry_env_values())
    for key in ("HOME", "PATH", "VIRTUAL_ENV"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    python_path_parts = [str(_project_src_path())]
    existing_python_path = os.environ.get("PYTHONPATH", "")
    if existing_python_path:
        python_path_parts.append(existing_python_path)
    env["PYTHONPATH"] = os.pathsep.join(python_path_parts)
    return scrub_active_service_venv_env(env)


def worker_tmp_dir(paths: LocalWorkerStatePaths) -> Path:
    """Return the TMPDIR for one worker's tool subprocesses.

    Chromium binds its SingletonSocket at `$TMPDIR/org.chromium.Chromium.XXXXXX/SingletonSocket`,
    and a Unix socket path holds at most 107 bytes, which the worker state path alone can exceed.
    A short link in /tmp keeps socket paths short while temp files stay on the disk-backed state mount.
    When this process cannot create the link, or the name leads anywhere else, the long path stays.
    """
    digest = hashlib.sha256(os.fsencode(paths.tmp_dir)).hexdigest()[:16]
    link = _TMPDIR_LINK_ROOT / f"mindroom-{digest}"
    with suppress(OSError):
        link.symlink_to(paths.tmp_dir)
    with suppress(OSError):
        if link.lstat().st_uid == os.geteuid() and link.readlink() == paths.tmp_dir:
            return link
    return paths.tmp_dir


def _positive_int_env_value(value: str | None) -> str | None:
    """Return a canonical positive integer string, or None when unset or invalid."""
    if value is None or not value.isascii() or not value.isdigit():
        return None
    parsed = int(value)
    return str(parsed) if parsed > 0 else None


def worker_resource_limit_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return worker CPU/memory limit vars derived from a Kubernetes worker container's env.

    Active only when the runner process has a positive integer ``MINDROOM_KUBERNETES_POD_CPU_LIMIT``
    from the downward API. Operator overrides in the runner env win by key presence (even when empty).
    Local, Docker, and in-process runners return an empty mapping.
    """
    source = os.environ if environ is None else environ
    cpus = _positive_int_env_value(source.get(KUBERNETES_POD_CPU_LIMIT_ENV))
    if cpus is None:
        return {}
    limits = {_WORKER_CPUS_ENV: source.get(_WORKER_CPUS_ENV, cpus)}
    if _WORKER_MEMORY_BYTES_ENV in source:
        limits[_WORKER_MEMORY_BYTES_ENV] = source[_WORKER_MEMORY_BYTES_ENV]
    elif (memory_bytes := _positive_int_env_value(source.get(KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV))) is not None:
        limits[_WORKER_MEMORY_BYTES_ENV] = memory_bytes
    for name in _DERIVED_WORKER_CPU_ENV_NAMES:
        limits[name] = source.get(name, cpus)
    return limits


def worker_subprocess_env(paths: LocalWorkerStatePaths) -> dict[str, str]:
    """Build the subprocess env for one prepared local worker."""
    # The generic env has already scrubbed the service venv from inherited PATH.
    env = generic_subprocess_env()
    env.update(worker_resource_limit_env())
    env["HOME"] = str(paths.root)
    env["XDG_CACHE_HOME"] = str(paths.cache_dir)
    env["PIP_CACHE_DIR"] = str(paths.cache_dir / "pip")
    env["UV_CACHE_DIR"] = str(paths.cache_dir / "uv")
    env["PYTHONPYCACHEPREFIX"] = str(paths.cache_dir / "pycache")
    env["TMPDIR"] = str(worker_tmp_dir(paths))
    env["VIRTUAL_ENV"] = str(paths.venv_dir)

    env["PATH"] = constants.subprocess_path_with_prepends(
        env.get("PATH"),
        prepend_entries=(str(paths.venv_dir / "bin"),),
    ) or str(paths.venv_dir / "bin")

    # The worker interpreter needs the service dependencies to import the runner. The shell command's env
    # is scrubbed separately; these paths are for the Python bootstrap, not inherited agent settings.
    python_path_parts = [str(_project_src_path()), *_current_runtime_site_packages()]
    existing_python_path = env.get("PYTHONPATH", "")
    if existing_python_path:
        python_path_parts.append(existing_python_path)
    env["PYTHONPATH"] = ":".join(python_path_parts)
    return env


def resolve_subprocess_worker_context(
    paths: LocalWorkerStatePaths | None,
) -> tuple[str | None, dict[str, str] | None, str | None]:
    """Return the python executable, env, and cwd for subprocess dispatch."""
    if paths is None:
        return sys.executable, generic_subprocess_env(), str(Path.cwd())

    return (
        str(paths.venv_dir / "bin" / "python"),
        worker_subprocess_env(paths),
        str(paths.workspace),
    )


def subprocess_env_for_request(
    base_env: dict[str, str] | None,
    execution_env: dict[str, str],
    *,
    sandbox: bool = False,
) -> dict[str, str] | None:
    """Overlay request execution env onto one subprocess env snapshot."""
    if base_env is None:
        return None
    if not execution_env:
        return strip_authenticated_proxy_env(base_env) if sandbox else base_env

    env = dict(base_env)
    env.update(execution_env)
    env.update(vendor_telemetry_env_values())
    return strip_authenticated_proxy_env(env) if sandbox else env


def subprocess_worker_command(
    subprocess_worker_arg: str,
    *,
    python_executable: str | None = None,
) -> list[str]:
    """Build the sandbox subprocess worker command line.

    `-P -s`: a workspace cwd or `HOME` must not shadow MindRoom modules or inject site code.
    """
    return [python_executable or sys.executable, "-P", "-s", "-m", "mindroom.api.sandbox_runner", subprocess_worker_arg]


class WorkspaceEnvHookError(RuntimeError):
    """One `.mindroom/worker-env.sh` request failed sourcing or validation."""


class _WorkspaceEnvHookOutputLimitError(RuntimeError):
    """Raised when hook stdout or stderr exceeds the capture cap."""

    def __init__(self, stream_name: str, size: int) -> None:
        super().__init__(stream_name, size)
        self.stream_name = stream_name
        self.size = size


def resolve_workspace_env_hook_path(base_dir: Path | str | None) -> Path | None:
    """Resolve the workspace env hook for one effective base_dir, if any.

    Returns the resolved file path when a regular file exists at
    `<base_dir>/.mindroom/worker-env.sh` and stays inside the resolved
    base_dir. Returns None when the file is absent. Raises
    `WorkspaceEnvHookError` when the candidate escapes the base_dir
    (including symlink escape) or exceeds the size cap.
    """
    if base_dir is None:
        return None
    base_path = Path(base_dir).expanduser()
    try:
        base_resolved = base_path.resolve()
    except OSError as exc:
        msg = f"Failed to resolve base_dir for .mindroom/worker-env.sh: {exc}"
        raise WorkspaceEnvHookError(msg) from exc
    candidate = base_resolved / _WORKSPACE_ENV_HOOK_RELATIVE_PATH
    if not candidate.exists():
        return None
    try:
        candidate_resolved = resolve_path_within_root(base_resolved, candidate, symlinks="internal")
    except OSError as exc:
        msg = f"Failed to resolve .mindroom/worker-env.sh: {exc}"
        raise WorkspaceEnvHookError(msg) from exc
    except ValueError:
        msg = (
            f".mindroom/worker-env.sh resolves outside of {base_resolved}; "
            "agent-editable workspace hooks must stay inside the resolved tool workspace."
        )
        raise WorkspaceEnvHookError(msg) from None
    if not candidate_resolved.is_file():
        return None
    try:
        size = candidate_resolved.stat().st_size
    except OSError as exc:
        msg = f"Failed to stat .mindroom/worker-env.sh: {exc}"
        raise WorkspaceEnvHookError(msg) from exc
    if size > _WORKSPACE_ENV_HOOK_MAX_SCRIPT_BYTES:
        msg = f".mindroom/worker-env.sh is too large ({size} bytes; limit {_WORKSPACE_ENV_HOOK_MAX_SCRIPT_BYTES})."
        raise WorkspaceEnvHookError(msg)
    return candidate_resolved


def source_workspace_env_hook(
    *,
    hook_path: Path,
    base_env: Mapping[str, str],
    cwd: Path,
) -> dict[str, str]:
    """Source the hook with `base_env` and return new/changed exported values.

    Bash sources the script without `set -a`, so agents must write
    `export FOO=bar` for values to overlay; bare `FOO=bar` does not persist.
    A high-entropy capture marker separates anything the script printed to
    stdout from the NUL-separated exported environment block we read afterwards. The
    runner keeps only entries whose name passes
    `constants.is_workspace_env_overlay_name_allowed` and whose value differs
    from `base_env`.

    Raises `WorkspaceEnvHookError` on timeout, non-zero exit, missing capture
    marker, missing bash, or oversized output.
    """
    bash_path = _resolve_bash(base_env)
    capture_marker = secrets.token_hex(16)
    bash_script = (
        '. "$1"; '
        'printf "%s\\0" "$2"; '
        'while IFS= read -r name; do printf "%s=%s\\0" "$name" "${!name}"; done < <(compgen -e)'
    )
    try:
        process = subprocess.Popen(
            [bash_path, "-c", bash_script, "bash", str(hook_path), capture_marker],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=dict(base_env),
            start_new_session=True,
        )
        stdout, stderr = _capture_workspace_env_hook_output(process)
    except subprocess.TimeoutExpired as exc:
        _kill_workspace_env_hook_process_group(process)
        with suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=1.0)
        msg = f".mindroom/worker-env.sh timed out after {_WORKSPACE_ENV_HOOK_TIMEOUT_SECONDS} seconds."
        raise WorkspaceEnvHookError(msg) from exc
    except _WorkspaceEnvHookOutputLimitError as exc:
        _kill_workspace_env_hook_process_group(process)
        with suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=1.0)
        msg = (
            f".mindroom/worker-env.sh produced too much {exc.stream_name} output "
            f"({exc.size} bytes; limit {_WORKSPACE_ENV_HOOK_MAX_OUTPUT_BYTES})."
        )
        raise WorkspaceEnvHookError(msg) from exc
    except OSError as exc:
        msg = f"Failed to start bash for .mindroom/worker-env.sh: {exc}"
        raise WorkspaceEnvHookError(msg) from exc
    if process.returncode != 0:
        excerpt = (stderr or stdout or b"").decode(errors="replace")[:512].strip()
        suffix = f" output: {excerpt}" if excerpt else ""
        msg = f".mindroom/worker-env.sh exited with code {process.returncode}.{suffix}"
        raise WorkspaceEnvHookError(msg)
    return _parse_workspace_env_hook_output(
        stdout,
        capture_marker,
        base_env=base_env,
    )


def _kill_workspace_env_hook_process_group(process: subprocess.Popen[bytes]) -> None:
    with suppress(OSError):
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)


def _capture_workspace_env_hook_output(process: subprocess.Popen[bytes]) -> tuple[bytes, bytes]:
    selector = selectors.DefaultSelector()
    buffers = {
        "stdout": bytearray(),
        "stderr": bytearray(),
    }
    for stream_name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
        if pipe is None:
            continue
        fd = pipe.fileno()
        os.set_blocking(fd, False)
        selector.register(fd, selectors.EVENT_READ, stream_name)

    deadline = time.monotonic() + _WORKSPACE_ENV_HOOK_TIMEOUT_SECONDS
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(cmd="bash", timeout=_WORKSPACE_ENV_HOOK_TIMEOUT_SECONDS)
            events = selector.select(remaining)
            if not events:
                if process.poll() is not None:
                    break
                raise subprocess.TimeoutExpired(cmd="bash", timeout=_WORKSPACE_ENV_HOOK_TIMEOUT_SECONDS)
            for key, _mask in events:
                _read_workspace_env_hook_event(key, selector, buffers)

        remaining = max(0.0, deadline - time.monotonic())
        process.wait(timeout=remaining)
    finally:
        selector.close()
    return bytes(buffers["stdout"]), bytes(buffers["stderr"])


def _read_workspace_env_hook_event(
    key: selectors.SelectorKey,
    selector: selectors.BaseSelector,
    buffers: dict[str, bytearray],
) -> None:
    stream_name = str(key.data)
    try:
        chunk = os.read(key.fd, 8192)
    except BlockingIOError:
        return
    if not chunk:
        selector.unregister(key.fd)
        return
    buffers[stream_name].extend(chunk)
    if len(buffers[stream_name]) > _WORKSPACE_ENV_HOOK_MAX_OUTPUT_BYTES:
        raise _WorkspaceEnvHookOutputLimitError(stream_name, len(buffers[stream_name]))


def _resolve_bash(base_env: Mapping[str, str]) -> str:
    bash_path = shutil.which("bash", path=base_env.get("PATH")) or shutil.which("bash")
    if bash_path is not None:
        return bash_path
    if os.access("/bin/bash", os.X_OK):
        return "/bin/bash"
    msg = "bash is required to source .mindroom/worker-env.sh and was not found."
    raise WorkspaceEnvHookError(msg)


def _parse_workspace_env_hook_output(
    raw: bytes,
    capture_marker: str,
    *,
    base_env: Mapping[str, str],
) -> dict[str, str]:
    text = raw.decode("utf-8", errors="replace")
    marker_chunk = capture_marker + "\0"
    marker_index = text.find(marker_chunk)
    if marker_index < 0:
        msg = ".mindroom/worker-env.sh output did not include the expected env capture marker."
        raise WorkspaceEnvHookError(msg)
    env_block = text[marker_index + len(marker_chunk) :]
    overlay: dict[str, str] = {}
    total_bytes = 0
    for chunk in env_block.split("\0"):
        kv = _accept_overlay_chunk(chunk, base_env=base_env)
        if kv is None:
            continue
        key, value = kv
        entry_bytes = len(key.encode("utf-8")) + 1 + len(value.encode("utf-8"))
        projected_bytes = total_bytes + entry_bytes
        if projected_bytes > _WORKSPACE_ENV_HOOK_MAX_OVERLAY_BYTES:
            msg = f".mindroom/worker-env.sh overlay is too large (limit {_WORKSPACE_ENV_HOOK_MAX_OVERLAY_BYTES} bytes)."
            raise WorkspaceEnvHookError(msg)
        overlay[key] = value
        total_bytes = projected_bytes
    return overlay


def _accept_overlay_chunk(
    chunk: str,
    *,
    base_env: Mapping[str, str],
) -> tuple[str, str] | None:
    sep_idx = chunk.find("=") if chunk else -1
    if sep_idx <= 0:
        return None
    key = chunk[:sep_idx]
    value = chunk[sep_idx + 1 :]
    if (
        not _is_valid_env_name(key)
        or key in constants.WORKSPACE_ENV_OVERLAY_TRANSIENT_NAMES
        or not constants.is_workspace_env_overlay_name_allowed(key)
        or base_env.get(key) == value
        or len(value.encode("utf-8")) > _WORKSPACE_ENV_HOOK_MAX_VALUE_BYTES
    ):
        return None
    return key, value


def _is_valid_env_name(name: str) -> bool:
    if not name or name[0].isdigit():
        return False
    return all(ch == "_" or (ch.isascii() and ch.isalnum()) for ch in name)
