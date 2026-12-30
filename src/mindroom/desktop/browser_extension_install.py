"""Bundled extension sync and Chromium Native Messaging host manifest installer."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from mindroom.desktop.native_messaging_framing import (
    MINDROOM_BROWSER_EXTENSION_ID,
    NATIVE_MESSAGING_HOST_NAME,
    allowed_browser_extension_origins,
    compute_extension_id,
)
from mindroom.logging_config import get_logger

logger = get_logger(__name__)

_LEGACY_INSTALL_STAMP_FILE = "mindroom-install-stamp.txt"

_MACOS_CHROME_HOST_DIR_PARTS = ("Library", "Application Support", "Google", "Chrome", "NativeMessagingHosts")
_MACOS_BROWSER_HOST_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Chrome", _MACOS_CHROME_HOST_DIR_PARTS),
    ("Brave", ("Library", "Application Support", "BraveSoftware", "Brave-Browser", "NativeMessagingHosts")),
    ("Chrome Beta", ("Library", "Application Support", "Google", "Chrome Beta", "NativeMessagingHosts")),
    ("Chrome Canary", ("Library", "Application Support", "Google", "Chrome Canary", "NativeMessagingHosts")),
    ("Chromium", ("Library", "Application Support", "Chromium", "NativeMessagingHosts")),
    ("Edge", ("Library", "Application Support", "Microsoft Edge", "NativeMessagingHosts")),
    ("Arc", ("Library", "Application Support", "Arc", "User Data", "NativeMessagingHosts")),
    ("Vivaldi", ("Library", "Application Support", "Vivaldi", "NativeMessagingHosts")),
)

_MACOS_BROWSER_BUNDLES = {
    "Brave": "Brave Browser.app",
    "Chrome": "Google Chrome.app",
    "Chrome Beta": "Google Chrome Beta.app",
    "Chrome Canary": "Google Chrome Canary.app",
    "Chromium": "Chromium.app",
    "Edge": "Microsoft Edge.app",
    "Arc": "Arc.app",
    "Vivaldi": "Vivaldi.app",
}

_LINUX_BROWSER_HOST_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Brave", (".config", "BraveSoftware", "Brave-Browser", "NativeMessagingHosts")),
    ("Chrome", (".config", "google-chrome", "NativeMessagingHosts")),
    ("Chrome Beta", (".config", "google-chrome-beta", "NativeMessagingHosts")),
    ("Chrome Dev", (".config", "google-chrome-unstable", "NativeMessagingHosts")),
    ("Chrome Canary", (".config", "google-chrome-canary", "NativeMessagingHosts")),
    ("Chromium", (".config", "chromium", "NativeMessagingHosts")),
    ("Edge", (".config", "microsoft-edge", "NativeMessagingHosts")),
    ("Vivaldi", (".config", "vivaldi", "NativeMessagingHosts")),
)


class _InspectionError(TypedDict):
    code: str
    message: str


type _BrowserManifestState = Literal["ready", "unverified", "missing", "invalid", "write_failed"]


class _BrowserManifestStatus(TypedDict):
    """Registration state; ``ready`` means the managed launcher passed static checks."""

    browser_name: str
    manifest_path: str
    state: _BrowserManifestState
    error: _InspectionError | None


class BrowserExtensionInspection(TypedDict):
    """The helper-managed unpacked copy and browser registrations, not the browser's loaded extension."""

    extension_dir: str
    extension_id: str
    installed_extension_id: str | None
    id_matches: bool
    installed_version: str | None
    bundled_version: str | None
    update_available: bool
    extension_error: _InspectionError | None
    browsers: list[_BrowserManifestStatus]


@dataclass(frozen=True, slots=True)
class InstalledNativeMessagingManifest:
    """One browser Native Messaging host manifest installed on disk."""

    browser_name: str
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class BrowserExtensionInstallResult:
    """Successful manifest writes and inspection results for every attempted path."""

    extension_dir: Path
    extension_id: str
    host_executable: Path
    manifests: tuple[InstalledNativeMessagingManifest, ...]
    inspection: BrowserExtensionInspection


def _bundled_browser_extension_dir() -> Path:
    """Locate the bundled MindRoom MV3 browser extension directory."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        candidates.append(Path(meipass) / "browser-extension")
    candidates.append(Path(__file__).resolve().parent / "browser_extension")
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate
    msg = "Bundled MindRoom browser extension assets could not be found."
    raise FileNotFoundError(msg)


def _read_inspection_file(path: Path, *, dir_fd: int | None = None) -> bytes:
    # These paths are user-owned; never block on a FIFO or read unbounded input.
    limit = 65_536
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags) if dir_fd is None else os.open(path, flags | os.O_NOFOLLOW, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            msg = "Not a regular file."
            raise ValueError(msg)
        with os.fdopen(fd, "rb", closefd=False) as source:
            raw = source.read(limit + 1)
    finally:
        os.close(fd)
    if len(raw) > limit:
        msg = "File exceeds the size limit."
        raise ValueError(msg)
    return raw


def _read_manifest(path: Path, *, dir_fd: int | None = None) -> dict[str, object]:
    manifest = json.loads(_read_inspection_file(path, dir_fd=dir_fd))
    if not isinstance(manifest, dict):
        msg = "Manifest is not a JSON object."
        raise ValueError(msg)  # noqa: TRY004 - malformed file contents, not the caller's type
    return manifest


def _manifest_extension_id(manifest: dict[str, object]) -> str | None:
    key = manifest.get("key")
    return compute_extension_id(key) if isinstance(key, str) else None


def _manifest_version(manifest: dict[str, object]) -> str | None:
    version = manifest.get("version")
    return (version.strip() or None) if isinstance(version, str) else None


def bundled_browser_extension_version(source_dir: Path | None = None) -> str | None:
    """Read the bundled manifest version, if available."""
    try:
        source = _bundled_browser_extension_dir() if source_dir is None else source_dir
        return _manifest_version(_read_manifest(source / "manifest.json"))
    except (OSError, RecursionError, ValueError):
        return None


def _version_tuple(version: str | None) -> tuple[int, ...]:
    if version is None or not re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,5}){0,3}", version.strip()):
        return ()
    parts = tuple(map(int, version.strip().split(".")))
    return parts if all(part <= 65_535 for part in parts) else ()


def _mv3_version(manifest: dict[str, object]) -> str | None:
    manifest_version = manifest.get("manifest_version")
    name = manifest.get("name")
    version = manifest.get("version")
    if type(manifest_version) is not int or manifest_version != 3:
        return None
    if not isinstance(name, str) or not name.strip() or not isinstance(version, str):
        return None
    # Chrome requires the raw spelling to be canonical, unlike the running-version comparison.
    parts = _version_tuple(version)
    return version if any(parts) and version == ".".join(map(str, parts)) else None


def is_extension_version_outdated(running_version: str | None, bundled_version: str | None) -> bool:
    """Return whether the running extension is unknown or older than a known bundle."""
    bundled = _version_tuple(bundled_version)
    if not bundled:
        return False
    running = _version_tuple(running_version)
    width = max(len(running), len(bundled))
    return not running or running + (0,) * (width - len(running)) < bundled + (0,) * (width - len(bundled))


def _default_user_extension_dir(*, home: Path | None = None, platform: str | None = None) -> Path:
    """Return the stable per-user unpacked extension directory for the active platform."""
    base_home = Path.home() if home is None else home
    target_platform = sys.platform if platform is None else platform
    if target_platform == "darwin":
        return base_home / "Library" / "Application Support" / "MindRoom" / "browser-extension"
    return base_home / ".local" / "share" / "mindroom" / "browser-extension"


def _atomic_write_bytes(dest: Path, content: bytes, *, mode: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            tmp_path.chmod(mode)
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_chrome_web_store_zip(output_path: Path, *, source_dir: Path | None = None) -> Path:
    """Atomically write a deterministic Chrome Web Store archive without the unpacked key."""
    src = _bundled_browser_extension_dir() if source_dir is None else source_dir
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 3 or not _manifest_version(manifest):
        msg = "Chrome Web Store packaging requires a versioned Manifest V3 extension."
        raise ValueError(msg)
    if {"host_permissions", "content_scripts"} & manifest.keys():
        msg = "Chrome Web Store packaging does not allow host_permissions or content_scripts."
        raise ValueError(msg)
    output = output_path.absolute()
    files = {}
    for file in src.rglob("*"):
        rel = file.relative_to(src)
        if rel.as_posix() == _LEGACY_INSTALL_STAMP_FILE or any(part.startswith(".") for part in rel.parts):
            continue
        if file.is_file() and file.absolute() != output:
            files[rel.as_posix()] = file
    icons = manifest.get("icons")
    action = manifest.get("action")
    action_icon = action.get("default_icon") if isinstance(action, dict) else None
    action_icons = (
        action_icon.values() if isinstance(action_icon, dict) else (() if action_icon is None else (action_icon,))
    )
    if (
        not isinstance(icons, dict)
        or any(str(size) not in icons for size in (16, 32, 48, 128))
        or any(not isinstance(icon, str) or icon not in files for icon in (*icons.values(), *action_icons))
    ):
        msg = "Chrome Web Store packaging requires the declared extension icons to exist."
        raise ValueError(msg)
    manifest.pop("key", None)
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        for name, file in sorted(files.items()):
            data = (json.dumps(manifest, indent=2) + "\n").encode() if name == "manifest.json" else file.read_bytes()
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    _atomic_write_bytes(output_path, archive.getvalue(), mode=0o644)
    return output_path


def _validate_extension_destination(path: Path) -> None:
    msg = f"Refusing to replace {path}: expected an empty directory or an existing MindRoom extension."
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        return  # Replace the link itself; never inspect its referent.
    if not stat.S_ISDIR(mode):
        raise ValueError(msg)

    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with os.scandir(fd) as entries:
                if next(entries, None) is None:
                    return
            manifest = _read_manifest(Path("manifest.json"), dir_fd=fd)
        finally:
            os.close(fd)
        if _mv3_version(manifest) is not None and _manifest_extension_id(manifest) == MINDROOM_BROWSER_EXTENSION_ID:
            return
    except (OSError, RecursionError, ValueError):
        pass
    raise ValueError(msg)


def _sync_browser_extension_dir(
    dest_dir: Path | None = None,
    *,
    source_dir: Path | None = None,
) -> Path:
    """Atomically sync the bundled MV3 extension directory to ``dest_dir``."""
    src = _bundled_browser_extension_dir() if source_dir is None else source_dir.resolve()
    manifest_file = src / "manifest.json"
    if not manifest_file.is_file():
        msg = f"Extension source directory is missing manifest.json: {src}"
        raise FileNotFoundError(msg)
    manifest = _read_manifest(manifest_file)
    if _manifest_extension_id(manifest) != MINDROOM_BROWSER_EXTENSION_ID:
        msg = "Bundled extension manifest key does not match MINDROOM_BROWSER_EXTENSION_ID."
        raise ValueError(msg)

    dest = _default_user_extension_dir() if dest_dir is None else dest_dir.expanduser()
    target = dest.parent.resolve() / dest.name  # Replace a destination symlink, not its referent.
    _validate_extension_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.staging-{uuid4().hex[:8]}"
    backup = target.parent / f".{target.name}.backup-{uuid4().hex[:8]}"
    moved_old = False
    try:
        shutil.copytree(src, staging)
        # copytree preserves the top-level mode, which can be read-only in packaged builds.
        staging.chmod(stat.S_IMODE(staging.stat().st_mode) | stat.S_IWUSR)
        if target.exists() or target.is_symlink():
            target.rename(backup)
            moved_old = True
            _validate_extension_destination(backup)  # Validate the moved entry, not what was present before staging.
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if moved_old and not (target.exists() or target.is_symlink()):
            backup.rename(target)
        # If another entry obstructs rollback, leave the backup intact.
        raise
    if moved_old:
        _validate_extension_destination(backup)
        if backup.is_symlink():
            backup.unlink(missing_ok=True)
        else:
            shutil.rmtree(backup, ignore_errors=True)
    return target


def _installed_browser_extension_version() -> str | None:
    """Read the version staged in the default unpacked directory, without modifying it."""
    try:
        manifest = _read_manifest(_default_user_extension_dir() / "manifest.json")
        if _manifest_extension_id(manifest) != MINDROOM_BROWSER_EXTENSION_ID:
            return None
        return _mv3_version(manifest)
    except (OSError, RuntimeError, ValueError):
        return None


def sync_installed_browser_extension() -> None:
    """Refresh an outdated unpacked install, leaving developer symlinks alone."""
    try:
        dest = _default_user_extension_dir()
        if dest.is_symlink() or (dest / "manifest.json").is_symlink():
            return
        if (version := _installed_browser_extension_version()) is None:
            return
        source = _bundled_browser_extension_dir()
        if is_extension_version_outdated(version, bundled_browser_extension_version(source)):
            _sync_browser_extension_dir(dest, source_dir=source)
    except (OSError, RuntimeError, ValueError):
        logger.warning("Failed to sync installed browser extension", exc_info=True)


_LAUNCHER_NAME = "mindroom-browser-host"
_LAUNCHER_PREFIX = "#!/bin/sh\nexec "
_LAUNCHER_SUFFIX = ' -m mindroom.desktop.native_entry "$@"\n'


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _has_browser_profile(path: Path) -> bool:
    # Pre-registration can create the profile directory without the browser ever being installed.
    try:
        return any(child.name != "NativeMessagingHosts" for child in path.iterdir())
    except OSError:
        return False


def _browser_manifest_paths(
    *,
    home: Path | None = None,
    platform: str | None = None,
    include_missing: bool = False,
    applications_dir: Path | None = None,
) -> list[tuple[str, Path, Path | None]]:
    """Find each detected browser's primary manifest and optional fallback."""
    base_home = Path.home() if home is None else home
    target_platform = sys.platform if platform is None else platform
    entries = _MACOS_BROWSER_HOST_DIRS if target_platform == "darwin" else _LINUX_BROWSER_HOST_DIRS
    apps_dirs = (applications_dir or Path("/Applications"), base_home / "Applications")
    app_bundles = (
        {name for name, bundle in _MACOS_BROWSER_BUNDLES.items() if any(_is_directory(d / bundle) for d in apps_dirs)}
        if target_platform == "darwin"
        else set()
    )
    manifest_name = f"{NATIVE_MESSAGING_HOST_NAME}.json"
    found: list[tuple[str, Path, Path | None]] = []
    for browser_name, parts in entries:
        host_dir = base_home.joinpath(*parts)
        if not (include_missing or browser_name in app_bundles or _has_browser_profile(host_dir.parent)):
            continue
        primary, fallback = host_dir / manifest_name, None
        if target_platform == "darwin" and browser_name == "Brave":
            shared = base_home.joinpath(*_MACOS_CHROME_HOST_DIR_PARTS, manifest_name)
            # Avoid creating Brave's profile before first launch, but keep its Chrome fallback registered.
            if include_missing or _is_directory(host_dir.parent):
                fallback = shared
            else:
                primary = shared
        found.append((browser_name, primary, fallback))
    return found


def _build_native_messaging_manifest(host_executable: Path) -> dict[str, object]:
    """Build the Chrome Native Messaging host manifest with pinned allowed origins."""
    return {
        "name": NATIVE_MESSAGING_HOST_NAME,
        "description": "MindRoom Browser Control Native Messaging Host",
        "path": str(host_executable),
        "type": "stdio",
        "allowed_origins": list(allowed_browser_extension_origins()),
    }


def _is_executable(path: Path) -> bool:
    return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)


def _launcher_interpreter(path: Path) -> Path | None:
    """Recognize the exact wrapper we write, without interpreting arbitrary shell syntax."""
    try:
        script = _read_inspection_file(path).decode()
        if script.startswith(_LAUNCHER_PREFIX) and script.endswith(_LAUNCHER_SUFFIX):
            quoted_python = script.removeprefix(_LAUNCHER_PREFIX).removesuffix(_LAUNCHER_SUFFIX)
            args = shlex.split(quoted_python)
            if len(args) == 1 and shlex.quote(args[0]) == quoted_python:
                return Path(args[0])
    except (OSError, ValueError):
        pass
    return None


def _inspect_registered_host(raw: object) -> tuple[_BrowserManifestState, _InspectionError | None]:
    if not isinstance(raw, str) or not _is_executable(host := Path(raw)):
        return "invalid", {"code": "invalid_host", "message": "The registered helper is stale or not executable."}
    if host.name == _LAUNCHER_NAME and (python := _launcher_interpreter(host)) is not None:
        if not _is_executable(python):
            return "invalid", {
                "code": "invalid_host",
                "message": "The registered helper's Python is missing or not executable. Reinstall the browser host.",
            }
        return "ready", None
    if getattr(sys, "frozen", False) and host == Path(sys.executable).resolve():
        return "ready", None
    return "unverified", None


def _inspect_browser_manifest(
    name: str,
    path: Path,
    write_error: _InspectionError | None = None,
) -> _BrowserManifestStatus:
    state: _BrowserManifestState
    error: _InspectionError | None = write_error
    if error is not None:
        state = "write_failed"
    else:
        try:
            manifest = _read_manifest(path)
            origins = manifest.get("allowed_origins")
            if (
                manifest.get("name") != NATIVE_MESSAGING_HOST_NAME
                or manifest.get("type") != "stdio"
                or not isinstance(origins, list)
                or not all(isinstance(origin, str) for origin in origins)
                or set(origins) != set(allowed_browser_extension_origins())
            ):
                state = "invalid"
                error = {"code": "invalid_registration", "message": "Unexpected name, type or origins."}
            else:
                state, error = _inspect_registered_host(manifest.get("path"))
        except FileNotFoundError:
            state = "missing"
            error = {"code": "manifest_missing", "message": "The Native Messaging manifest is not installed."}
        except (OSError, RecursionError, ValueError):
            state = "invalid"
            error = {"code": "manifest_unreadable", "message": "The Native Messaging manifest could not be read."}
    return {"browser_name": name, "manifest_path": str(path), "state": state, "error": error}


def _inspect_extension_copy(extension_dir: Path, source_dir: Path | None) -> BrowserExtensionInspection:
    bundled_version = bundled_browser_extension_version(source_dir)
    installed_version = installed_extension_id = None
    id_matches = False
    extension_error: _InspectionError | None = None
    try:
        manifest = _read_manifest(extension_dir / "manifest.json")
        installed_version = _mv3_version(manifest)
        installed_extension_id = _manifest_extension_id(manifest)
        id_matches = installed_extension_id == MINDROOM_BROWSER_EXTENSION_ID
        if not id_matches:
            extension_error = {
                "code": "extension_id_mismatch",
                "message": "The unpacked extension ID does not match MindRoom's.",
            }
        elif installed_version is None:
            extension_error = {
                "code": "invalid_extension_manifest",
                "message": "Expected a versioned Manifest V3 extension.",
            }
    except FileNotFoundError:
        extension_error = {"code": "extension_missing", "message": "The unpacked extension is not installed."}
    except (OSError, RecursionError, ValueError):
        extension_error = {
            "code": "extension_unreadable",
            "message": "The unpacked extension manifest could not be read.",
        }
    return {
        "extension_dir": str(extension_dir),
        "extension_id": MINDROOM_BROWSER_EXTENSION_ID,
        "installed_extension_id": installed_extension_id,
        "id_matches": id_matches,
        "installed_version": installed_version,
        "bundled_version": bundled_version if _version_tuple(bundled_version) else None,
        "update_available": extension_error is None
        and is_extension_version_outdated(installed_version, bundled_version),
        "extension_error": extension_error,
        "browsers": [],
    }


def inspect_browser_extension(
    *,
    home: Path | None = None,
    platform: str | None = None,
    applications_dir: Path | None = None,
) -> BrowserExtensionInspection:
    """Inspect the default installation and detected browsers without creating files or directories."""
    dest = _default_user_extension_dir(home=home, platform=platform)
    inspection = _inspect_extension_copy(dest, None)
    for name, primary, fallback in _browser_manifest_paths(
        home=home,
        platform=platform,
        applications_dir=applications_dir,
    ):
        status = _inspect_browser_manifest(name, primary)
        if status["state"] == "missing" and fallback is not None:
            status = _inspect_browser_manifest(name, fallback)
        inspection["browsers"].append(status)
    return inspection


def install_browser_extension(
    *,
    home: Path | None = None,
    platform: str | None = None,
    source_dir: Path | None = None,
    extension_dir: Path | None = None,
    host_executable: Path | None = None,
    include_missing_browsers: bool = False,
    applications_dir: Path | None = None,
) -> BrowserExtensionInstallResult:
    """Sync the unpacked MV3 extension and register its Native Messaging host manifests."""
    target_ext_dir = (
        _default_user_extension_dir(home=home, platform=platform) if extension_dir is None else extension_dir
    )
    synced_dir = _sync_browser_extension_dir(target_ext_dir, source_dir=source_dir)
    if host_executable is not None:
        resolved_host = Path(os.path.abspath(host_executable.expanduser()))  # noqa: PTH100 - preserve symlinks
    elif getattr(sys, "frozen", False):
        resolved_host = Path(sys.executable).resolve()
    else:
        resolved_host = synced_dir.parent / _LAUNCHER_NAME
        # Keep sys.executable unresolved so venv/uv symlinks retain pyvenv.cfg site-packages discovery.
        python_bin = shlex.quote(os.path.abspath(sys.executable))  # noqa: PTH100 - preserve venv symlinks
        script = f"{_LAUNCHER_PREFIX}{python_bin}{_LAUNCHER_SUFFIX}"
        _atomic_write_bytes(resolved_host, script.encode(), mode=0o755)

    manifest = _build_native_messaging_manifest(resolved_host)
    payload = (json.dumps(manifest, indent=2) + "\n").encode()
    installed: list[InstalledNativeMessagingManifest] = []
    attempted: set[Path] = set()
    inspection = _inspect_extension_copy(synced_dir, source_dir)
    for name, primary, fallback in _browser_manifest_paths(
        home=home,
        platform=platform,
        include_missing=include_missing_browsers,
        applications_dir=applications_dir,
    ):
        for path, label in ((primary, name), (fallback, f"{name} (Chrome compatibility)")):
            if path is None or path in attempted:
                continue
            attempted.add(path)
            error: _InspectionError | None = None
            try:
                _atomic_write_bytes(path, payload, mode=0o644)
            except OSError as exc:
                error = {
                    "code": "manifest_write_failed",
                    "message": exc.strerror or "Could not write the manifest.",
                }
            else:
                installed.append(InstalledNativeMessagingManifest(label, path))
            inspection["browsers"].append(_inspect_browser_manifest(label, path, error))
    return BrowserExtensionInstallResult(
        extension_dir=synced_dir,
        extension_id=MINDROOM_BROWSER_EXTENSION_ID,
        host_executable=resolved_host,
        manifests=tuple(installed),
        inspection=inspection,
    )


__all__ = [
    "BrowserExtensionInspection",
    "BrowserExtensionInstallResult",
    "InstalledNativeMessagingManifest",
    "bundled_browser_extension_version",
    "inspect_browser_extension",
    "install_browser_extension",
    "is_extension_version_outdated",
    "sync_installed_browser_extension",
]
