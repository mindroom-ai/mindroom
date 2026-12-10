"""Auto-install support for per-tool optional dependencies."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as importlib_metadata
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import tomllib
from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.file_locks import advisory_file_lock
from mindroom.vendor_telemetry import vendor_telemetry_env_values

if TYPE_CHECKING:
    from collections.abc import Iterator

    from packaging.requirements import Requirement

    from mindroom.constants import RuntimePaths

__all__ = [
    "auto_install_enabled",
    "auto_install_optional_extra_for_import_retry",
    "check_deps_installed",
    "ensure_optional_deps",
    "ensure_tool_deps",
    "install_command_for_current_python",
    "optional_dependency_environment",
]

_PACKAGE_NAME = "mindroom"
_RECEIPT_NAME = "uv-receipt.toml"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Found at import, as `mindroom/__init__.py` reads its version, so an install that replaces
# MindRoom's own metadata later cannot move the dependency lock or hide it.
_INSTALLATION_SITE_PACKAGES = Path(str(importlib_metadata.distribution(_PACKAGE_NAME).locate_file("")))


class _EnvironmentLockState(threading.local):
    held: bool = False
    exclusive: bool = False


_ENVIRONMENT_LOCK_STATE = _EnvironmentLockState()


def _environment_lock_path() -> Path:
    """Return the lock that every process running this MindRoom installation takes.

    The lock lives in the site-packages directory MindRoom is installed in: installs into MindRoom's
    own environment write there, and every process running it imports from there, including local
    worker tool subprocesses with their own TMPDIR and venv. The file is private to the account that
    creates it, so other local users can hold it only if they can already change those packages.
    When this user cannot open it, as in a read-only installation or one where another account
    created it, a private per-user directory in the OS temporary directory keeps other local users
    from creating or holding the lock.
    """
    lock_path = _INSTALLATION_SITE_PACKAGES / ".mindroom-optional-dependencies.lock"
    with suppress(OSError):
        os.close(os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o600))
        return lock_path
    key = hashlib.sha256(str(Path(sys.prefix).resolve()).encode()).hexdigest()
    if sys.platform == "win32":
        # Windows temporary directories are already per user.
        return Path(tempfile.gettempdir()) / "mindroom-optional-dependencies" / f"{key}.lock"
    uid = os.geteuid()
    lock_dir = Path(tempfile.gettempdir()) / f"mindroom-optional-dependencies-{uid}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    status = lock_dir.lstat()
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != uid or status.st_mode & 0o077:
        msg = f"{lock_dir} must be a directory that only the current user can access."
        raise PermissionError(msg)
    return lock_dir / f"{key}.lock"


@contextmanager
def optional_dependency_environment(*, exclusive: bool = False) -> Iterator[None]:
    """Coordinate optional imports and installs for one MindRoom installation.

    Imports share the lock; installers own it exclusively. Install before entering
    an import scope, so no reader attempts a non-atomic upgrade to a write lock.
    """
    state = _ENVIRONMENT_LOCK_STATE
    if state.held:
        if exclusive and not state.exclusive:
            msg = "Release the optional dependency import scope before installing dependencies."
            raise RuntimeError(msg)
        yield
        return
    with advisory_file_lock(_environment_lock_path(), exclusive=exclusive):
        state.held = True
        state.exclusive = exclusive
        try:
            yield
        finally:
            state.held = False
            state.exclusive = False


# Packages where the pip install name differs from the Python import name.
# Only includes cases where replacing dashes with underscores is insufficient.
_PIP_TO_IMPORT: dict[str, str] = {
    "beautifulsoup4": "bs4",
    "composio-core": "composio",
    "firecrawl-py": "firecrawl",
    "linkup-sdk": "linkup",
    "mem0ai": "mem0",
    "microsoft-copilot-sdk": "copilot",
    "newspaper4k": "newspaper",
    "google-api-python-client": "googleapiclient",
    "google-auth": "google.auth",
    "google-cloud-bigquery": "google.cloud.bigquery",
    "google-genai": "google.genai",
    "google-maps-places": "google.maps",
    "google-search-results": "serpapi",
    "pillow": "PIL",
    "pyobjc-framework-applicationservices": "ApplicationServices",
    "pyobjc-framework-cocoa": "AppKit",
    "pyobjc-framework-quartz": "Quartz",
    "pyobjc-framework-screencapturekit": "ScreenCaptureKit",
    "py-trello": "trello",
    "pygithub": "github",
    "python-docx": "docx",
    "pyyaml": "yaml",
    "relate-db": "relate",
    "tavily-python": "tavily",
    "spider-client": "spider",
}


def _pip_name_to_import(pip_name: str) -> str:
    """Convert a pip package name to its top-level import module name."""
    normalized = pip_name.strip().lower().replace("_", "-")
    # Strip version specifiers
    for sep in (">=", "<=", "==", ">", "<", "~=", "!="):
        if sep in normalized:
            normalized = normalized.split(sep, 1)[0].strip()
            break
    if normalized in _PIP_TO_IMPORT:
        return _PIP_TO_IMPORT[normalized]
    return normalized.replace("-", "_")


def _normalize_extra_name(extra_name: str) -> str:
    """Normalize extra names across pyproject and installed metadata conventions."""
    return extra_name.strip().lower().replace("_", "-")


def check_deps_installed(dependencies: list[str]) -> bool:
    """Check if all dependencies are importable using find_spec (no side effects)."""
    for dep in dependencies:
        module_name = _pip_name_to_import(dep)
        try:
            if importlib.util.find_spec(module_name) is None:
                return False
        except ModuleNotFoundError:
            # find_spec raises instead of returning None when a dotted name's parent package is missing.
            return False
    return True


def auto_install_enabled(runtime_paths: RuntimePaths) -> bool:
    """Return whether automatic tool dependency installation is enabled."""
    raw = runtime_paths.env_value("MINDROOM_NO_AUTO_INSTALL_TOOLS", default="")
    return raw.lower() not in {"1", "true", "yes"}


def _has_lockfile() -> bool:
    """Check if uv.lock is available alongside pyproject.toml."""
    return (_PROJECT_ROOT / "uv.lock").exists()


@cache
def _pyproject_optional_dependencies() -> dict[str, list[str]] | None:
    """Return the source checkout's optional extras and their requirements, or None for an installed package."""
    pyproject_path = _PROJECT_ROOT / "pyproject.toml"
    if not pyproject_path.exists():
        return None
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    return data.get("project", {}).get("optional-dependencies", {})


@cache
def _available_optional_extras() -> set[str]:
    """Discover available optional extras from pyproject or installed metadata."""
    if (optional := _pyproject_optional_dependencies()) is not None:
        return set(optional)

    try:
        metadata = importlib_metadata.metadata(_PACKAGE_NAME)
    except importlib_metadata.PackageNotFoundError:
        return set()
    return set(metadata.get_all("Provides-Extra") or [])


@cache
def _extra_requirements(extra_name: str) -> tuple[Requirement, ...]:
    """Return the requirements an optional extra adds on this platform, from pyproject or installed metadata."""
    # Imported at first use: the tool registry imports this module, and packaging is not part of its import surface.
    from packaging.requirements import Requirement  # noqa: PLC0415

    if (optional := _pyproject_optional_dependencies()) is not None:
        requirements = [Requirement(line) for line in optional.get(extra_name, [])]
    else:
        # Installed metadata lists every requirement once, marking the extras that add it.
        requirements = [
            requirement
            for requirement in map(Requirement, importlib_metadata.requires(_PACKAGE_NAME) or [])
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""})
        ]
    return tuple(
        requirement
        for requirement in requirements
        if requirement.marker is None or requirement.marker.evaluate({"extra": extra_name})
    )


def _unsupported_extra_requirements(extra_name: str) -> list[str]:
    """Describe each installed requirement of an optional extra whose version the extra does not allow.

    A requirement that is not installed is left to the import check; an installed one outside the extra's range counts
    even when the caller does not import it, since installing the extra replaces it.
    """
    resolved_extra_name = _resolve_optional_extra_name(extra_name)
    if resolved_extra_name is None:
        return []
    unsupported: list[str] = []
    for requirement in _extra_requirements(resolved_extra_name):
        try:
            installed_version = importlib_metadata.version(requirement.name)
        except importlib_metadata.PackageNotFoundError:
            continue
        if not requirement.specifier.contains(installed_version, prereleases=True):
            unsupported.append(f"{requirement.name} {installed_version} (needs {requirement.specifier})")
    return unsupported


def _resolve_optional_extra_name(extra_name: str) -> str | None:
    """Resolve an extra name against available extras with normalized matching."""
    available = _available_optional_extras()
    if extra_name in available:
        return extra_name

    normalized_name = _normalize_extra_name(extra_name)
    for available_name in sorted(available):
        if _normalize_extra_name(available_name) == normalized_name:
            return available_name
    return None


def _is_uv_tool_install() -> bool:
    """Check if running from a uv tool environment."""
    return (Path(sys.prefix) / _RECEIPT_NAME).exists()


def _in_virtualenv() -> bool:
    return sys.prefix != sys.base_prefix


def _get_current_uv_tool_extras() -> list[str]:
    """Read the MindRoom extras from a uv tool receipt, rejecting malformed requirements."""
    receipt = Path(sys.prefix) / _RECEIPT_NAME
    data = tomllib.loads(receipt.read_text(encoding="utf-8"))
    tool = data.get("tool")
    if isinstance(tool, dict) and isinstance(requirements := tool.get("requirements"), list):
        for requirement in requirements:
            if not isinstance(requirement, dict) or not isinstance(name := requirement.get("name"), str):
                break
            if name == _PACKAGE_NAME:
                extras = requirement.get("extras", [])
                if isinstance(extras, list) and all(isinstance(extra, str) for extra in extras):
                    return extras
                break
    msg = "Invalid MindRoom requirements in uv-receipt.toml."
    raise ValueError(msg)


def _merged_uv_tool_extras(extras: list[str]) -> list[str]:
    merged_by_name = {_normalize_extra_name(extra): extra for extra in _get_current_uv_tool_extras()}
    merged_by_name.update({_normalize_extra_name(extra): extra for extra in extras})
    return sorted(merged_by_name.values())


def _format_install_hint(extra_name: str) -> str:
    if not _is_uv_tool_install():
        return f"Install with: pip install '{_PACKAGE_NAME}[{extra_name}]'"
    try:
        merged_extras = _merged_uv_tool_extras([_resolve_optional_extra_name(extra_name) or extra_name])
    except (OSError, ValueError):
        # An unreadable or malformed receipt must not hide the dependency error.
        merged_extras = [extra_name]
    return f"Install with: uv tool install '{_PACKAGE_NAME}[{','.join(merged_extras)}]'"


def _find_uv_binary() -> str | None:
    """Find uv even when a service's PATH omits its install directory."""
    if uv := shutil.which("uv"):
        return str(Path(uv).absolute())
    user_candidates: tuple[Path, ...] = ()
    with suppress(OSError, RuntimeError):
        home = Path.home()
        user_candidates = (home / ".local/bin/uv", home / ".cargo/bin/uv")
    for candidate in (
        *user_candidates,
        Path("/opt/homebrew/bin/uv"),
        Path("/usr/local/bin/uv"),
        Path("/usr/bin/uv"),
    ):
        with suppress(OSError):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _install_via_uv_tool(extras: list[str]) -> bool:
    if (uv := _find_uv_binary()) is None:
        return False
    extras_str = ",".join(extras)
    package_spec = f"{_PACKAGE_NAME}[{extras_str}]"
    # Pin the exact interpreter this environment was created from (what stdlib `venv` uses) and skip
    # `--force`: a bare `X.Y` request resolving to another patch or arch, or `--force`, makes uv delete
    # the live environment before building, so a failed build would leave nothing behind. Without them
    # uv updates the environment in place, syncing it exactly to `extras`; callers pass the receipt's
    # extras merged with the new ones so installed extras are kept.
    base_python = sys._base_executable  # ty: ignore[missing-attribute]  # typeshed omits it
    cmd = [uv, "tool", "install", package_spec, "--python", base_python, "-q"]
    with suppress(FileNotFoundError):
        return subprocess.run(cmd, check=False, env={**os.environ, **vendor_telemetry_env_values()}).returncode == 0
    return False


def _current_python_has_module(module_name: str) -> bool:
    """Return whether the active interpreter can import a module."""
    return importlib.util.find_spec(module_name) is not None


def install_command_for_current_python() -> list[str]:
    """Build the pip/uv install command for the current interpreter."""
    in_venv = _in_virtualenv()
    # `-P -s`: the installer's cwd or `HOME` may be a workspace whose files must not shadow its modules.
    if _current_python_has_module("uv"):
        cmd = [sys.executable, "-P", "-s", "-m", "uv", "pip", "install", "--python", sys.executable]
    elif uv := _find_uv_binary():
        cmd = [uv, "pip", "install", "--python", sys.executable]
    else:
        cmd = [sys.executable, "-P", "-s", "-m", "pip", "install"]
        if not in_venv:
            cmd.append("--user")
        return cmd
    if not in_venv:
        cmd.append("--system")
    return cmd


def _install_via_uv_sync(extras: list[str]) -> bool:
    """Install extras using ``uv sync --locked --inexact`` for pinned versions from uv.lock."""
    if (uv := _find_uv_binary()) is None:
        return False
    cmd = [uv, "sync", "--locked", "--inexact", "--no-dev"]
    env = {**os.environ, **vendor_telemetry_env_values()}
    if _in_virtualenv():
        # Ensure uv targets the interpreter that is currently running MindRoom.
        cmd.extend(["--active", "--python", sys.executable])
        env["VIRTUAL_ENV"] = sys.prefix
    for extra in extras:
        cmd.extend(["--extra", extra])
    cmd.append("-q")
    with suppress(FileNotFoundError):
        return subprocess.run(cmd, check=False, capture_output=True, cwd=_PROJECT_ROOT, env=env).returncode == 0
    return False


def _install_in_environment(extras: list[str]) -> bool:
    extras_str = ",".join(extras)
    package_spec = f"{_PACKAGE_NAME}[{extras_str}]"
    cmd = [*install_command_for_current_python(), package_spec]
    result = subprocess.run(cmd, check=False, capture_output=True, env={**os.environ, **vendor_telemetry_env_values()})
    return result.returncode == 0


def _install_optional_extras(extras: list[str]) -> bool:
    """Install one or more optional extras into the current environment.

    Prefers ``uv sync --locked`` when uv.lock is available (exact pinned versions).
    Falls back to ``uv pip install`` or ``pip install`` otherwise.
    """
    with optional_dependency_environment(exclusive=True):
        if _is_uv_tool_install():
            try:
                merged_extras = _merged_uv_tool_extras(extras)
            except (OSError, ValueError):
                # Installing without the receipt's extras could remove existing dependencies.
                return False
            return _install_via_uv_tool(merged_extras)
        if _has_lockfile() and _in_virtualenv() and _find_uv_binary():
            return _install_via_uv_sync(extras)
        return _install_in_environment(extras)


def _auto_install_optional_extra(extra_name: str, runtime_paths: RuntimePaths) -> bool:
    """Auto-install an optional extra when supported and enabled."""
    if not auto_install_enabled(runtime_paths):
        return False
    with optional_dependency_environment():
        resolved_extra_name = _resolve_optional_extra_name(extra_name)
    if resolved_extra_name is None:
        return False
    return _install_optional_extras([resolved_extra_name])


def auto_install_optional_extra_for_import_retry(extra_name: str, runtime_paths: RuntimePaths) -> bool:
    """Auto-install an optional extra and invalidate import caches before a retry."""
    installed = _auto_install_optional_extra(extra_name, runtime_paths)
    if installed:
        importlib.invalidate_caches()
    return installed


def ensure_optional_deps(
    dependencies: list[str],
    extra_name: str,
    runtime_paths: RuntimePaths,
    *,
    missing_message: str | None = None,
    auto_install: bool = True,
) -> bool:
    """Check dependency versions and install the extra if needed, unless ``auto_install`` is false.

    Import the package inside ``optional_dependency_environment()`` afterwards,
    so the import cannot overlap another thread's install.
    """
    with optional_dependency_environment():
        installed = check_deps_installed(dependencies)
        # An installed version the extra does not allow counts as missing, so the extra installs again.
        unsupported = _unsupported_extra_requirements(extra_name) if installed else []
    if installed and not unsupported:
        return False
    if not auto_install or not auto_install_optional_extra_for_import_retry(extra_name, runtime_paths):
        install_hint = _format_install_hint(extra_name)
        if unsupported:
            missing_message = f"Unsupported dependency versions: {', '.join(unsupported)}. {install_hint}"
        elif missing_message is None:
            missing_message = f"Missing dependencies: {', '.join(dependencies)}. {install_hint}"
        raise ImportError(missing_message)
    return True


def ensure_tool_deps(
    dependencies: list[str],
    tool_extra: str,
    runtime_paths: RuntimePaths,
    *,
    missing_message: str | None = None,
) -> bool:
    """Ensure tool dependencies are installed, auto-installing via tool extra if needed."""
    return ensure_optional_deps(dependencies, tool_extra, runtime_paths, missing_message=missing_message)
