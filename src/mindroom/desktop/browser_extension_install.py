"""Bundled extension sync and Chromium Native Messaging host manifest installer."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from mindroom.desktop.native_messaging_framing import (
    MINDROOM_BROWSER_EXTENSION_ID,
    NATIVE_MESSAGING_HOST_NAME,
    allowed_browser_extension_origins,
    compute_extension_id,
)

logger = logging.getLogger(__name__)

_MACOS_BROWSER_HOST_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Brave", ("Library", "Application Support", "BraveSoftware", "Brave-Browser", "NativeMessagingHosts")),
    ("Chrome", ("Library", "Application Support", "Google", "Chrome", "NativeMessagingHosts")),
    ("Chrome Beta", ("Library", "Application Support", "Google", "Chrome Beta", "NativeMessagingHosts")),
    ("Chrome Canary", ("Library", "Application Support", "Google", "Chrome Canary", "NativeMessagingHosts")),
    ("Chromium", ("Library", "Application Support", "Chromium", "NativeMessagingHosts")),
    ("Edge", ("Library", "Application Support", "Microsoft Edge", "NativeMessagingHosts")),
    ("Arc", ("Library", "Application Support", "Arc", "User Data", "NativeMessagingHosts")),
    ("Vivaldi", ("Library", "Application Support", "Vivaldi", "NativeMessagingHosts")),
)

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


@dataclass(frozen=True, slots=True)
class InstalledNativeMessagingManifest:
    """One browser Native Messaging host manifest installed on disk."""

    browser_name: str
    manifest_path: Path


@dataclass(frozen=True, slots=True)
class BrowserExtensionInstallResult:
    """Paths written by ``install_browser_extension``."""

    extension_dir: Path
    extension_id: str
    host_executable: Path
    manifests: tuple[InstalledNativeMessagingManifest, ...]


def bundled_browser_extension_dir() -> Path:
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


def _manifest_version(manifest: object) -> str | None:
    version = manifest.get("version") if isinstance(manifest, dict) else None
    return (version.strip() or None) if isinstance(version, str) else None


def bundled_browser_extension_version(source_dir: Path | None = None) -> str | None:
    """Read the bundled manifest version, if available."""
    try:
        source = bundled_browser_extension_dir() if source_dir is None else source_dir
        return _manifest_version(json.loads((source / "manifest.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def _version_tuple(version: str | None) -> tuple[int, ...]:
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version.strip()):
        return ()
    try:
        return tuple(map(int, version.strip().split(".")))
    except ValueError:
        return ()


def is_extension_version_outdated(running_version: str | None, bundled_version: str | None) -> bool:
    """Return whether the running extension is unknown or older than a known bundle."""
    bundled = _version_tuple(bundled_version)
    if not bundled:
        return False
    running = _version_tuple(running_version)
    width = max(len(running), len(bundled))
    return not running or running + (0,) * (width - len(running)) < bundled + (0,) * (width - len(bundled))


def default_user_extension_dir(*, home: Path | None = None, platform: str | None = None) -> Path:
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


def build_chrome_web_store_zip(output_path: Path, *, source_dir: Path | None = None) -> Path:
    """Atomically write a deterministic Chrome Web Store archive without the unpacked key."""
    src = bundled_browser_extension_dir() if source_dir is None else source_dir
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
        if any(part.startswith(".") for part in rel.parts):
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


def sync_browser_extension_dir(
    dest_dir: Path | None = None,
    *,
    source_dir: Path | None = None,
) -> Path:
    """Atomically sync the bundled MV3 extension directory to ``dest_dir``."""
    src = bundled_browser_extension_dir() if source_dir is None else source_dir.resolve()
    manifest_file = src / "manifest.json"
    if not manifest_file.is_file():
        msg = f"Extension source directory is missing manifest.json: {src}"
        raise FileNotFoundError(msg)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    key = manifest.get("key")
    if not isinstance(key, str) or compute_extension_id(key) != MINDROOM_BROWSER_EXTENSION_ID:
        msg = "Bundled extension manifest key does not match MINDROOM_BROWSER_EXTENSION_ID."
        raise ValueError(msg)

    dest = default_user_extension_dir() if dest_dir is None else dest_dir.expanduser()
    target = dest.parent.resolve() / dest.name  # Replace a destination symlink, not its referent.
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.staging-{uuid4().hex[:8]}"
    backup = target.parent / f".{target.name}.backup-{uuid4().hex[:8]}"
    moved_old = False
    try:
        shutil.copytree(src, staging)
        if target.exists() or target.is_symlink():
            target.rename(backup)
            moved_old = True
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if moved_old and (backup.exists() or backup.is_symlink()):
            if not (target.exists() or target.is_symlink()):
                backup.rename(target)
            elif backup.is_symlink():
                backup.unlink(missing_ok=True)
            else:
                shutil.rmtree(backup, ignore_errors=True)
        raise
    if backup.is_symlink():
        backup.unlink(missing_ok=True)
    elif moved_old:
        shutil.rmtree(backup, ignore_errors=True)
    return target


def sync_installed_browser_extension() -> None:
    """Refresh an outdated unpacked install, leaving developer symlinks alone."""
    try:
        dest = default_user_extension_dir()
        manifest_file = dest / "manifest.json"
        if dest.is_symlink() or manifest_file.is_symlink() or not manifest_file.is_file():
            return
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        key = manifest.get("key") if isinstance(manifest, dict) else None
        if not isinstance(key, str) or compute_extension_id(key) != MINDROOM_BROWSER_EXTENSION_ID:
            return
        version = _manifest_version(manifest)
        if not _version_tuple(version):
            return
        source = bundled_browser_extension_dir()
        if is_extension_version_outdated(version, bundled_browser_extension_version(source)):
            sync_browser_extension_dir(dest, source_dir=source)
    except (OSError, RuntimeError, ValueError):
        logger.warning("Failed to sync installed browser extension", exc_info=True)


def resolve_native_messaging_host_executable(
    user_data_dir: Path,
    *,
    host_executable: Path | None = None,
) -> Path:
    """Return the Native Messaging host binary path, writing a launcher shim when running unfrozen."""
    if host_executable is not None:
        return Path(os.path.abspath(host_executable.expanduser()))  # noqa: PTH100 - preserve symlinks
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve()
    wrapper_path = user_data_dir / "mindroom-browser-host"
    # Keep sys.executable unresolved so venv/uv symlinks retain pyvenv.cfg site-packages discovery.
    python_bin = shlex.quote(os.path.abspath(sys.executable))  # noqa: PTH100 - preserve venv symlinks
    script = f'#!/bin/sh\nexec {python_bin} -m mindroom.desktop.native_entry "$@"\n'
    _atomic_write_bytes(wrapper_path, script.encode(), mode=0o755)
    return wrapper_path


_MACOS_CHROME_HOST_DIR_PARTS = ("Library", "Application Support", "Google", "Chrome", "NativeMessagingHosts")


def detect_browser_native_messaging_dirs(
    *,
    home: Path | None = None,
    platform: str | None = None,
    include_missing: bool = False,
    applications_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Detect installed Chromium-family browser ``NativeMessagingHosts`` directories."""
    base_home = Path.home() if home is None else home
    target_platform = sys.platform if platform is None else platform
    entries = _MACOS_BROWSER_HOST_DIRS if target_platform == "darwin" else _LINUX_BROWSER_HOST_DIRS
    found: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    for browser_name, parts in entries:
        host_dir = base_home.joinpath(*parts)
        if (include_missing or host_dir.parent.is_dir()) and host_dir not in seen_dirs:
            found.append((browser_name, host_dir))
            seen_dirs.add(host_dir)
    if target_platform == "darwin":
        apps_dir = Path("/Applications") if applications_dir is None and home is None else applications_dir
        brave_detected = any(name == "Brave" for name, _ in found) or (
            apps_dir is not None and (apps_dir / "Brave Browser.app").is_dir()
        )
        chrome_host_dir = base_home.joinpath(*_MACOS_CHROME_HOST_DIR_PARTS)
        # Brave on macOS reads Native Messaging manifests from Chrome's NativeMessagingHosts directory.
        if brave_detected and chrome_host_dir not in seen_dirs:
            found.append(("Brave (Chrome)", chrome_host_dir))
            seen_dirs.add(chrome_host_dir)
    return found


def build_native_messaging_manifest(host_executable: Path) -> dict[str, object]:
    """Build the Chrome Native Messaging host manifest with pinned allowed origins."""
    return {
        "name": NATIVE_MESSAGING_HOST_NAME,
        "description": "MindRoom Browser Control Native Messaging Host",
        "path": str(host_executable),
        "type": "stdio",
        "allowed_origins": list(allowed_browser_extension_origins()),
    }


def install_native_messaging_manifests(
    host_executable: Path,
    *,
    home: Path | None = None,
    platform: str | None = None,
    include_missing: bool = False,
) -> tuple[InstalledNativeMessagingManifest, ...]:
    """Atomically write ``chat.mindroom.browser.json`` for every detected Chromium browser."""
    manifest = build_native_messaging_manifest(host_executable)
    payload = (json.dumps(manifest, indent=2) + "\n").encode()
    installed: list[InstalledNativeMessagingManifest] = []
    for browser_name, host_dir in detect_browser_native_messaging_dirs(
        home=home,
        platform=platform,
        include_missing=include_missing,
    ):
        manifest_path = host_dir / f"{NATIVE_MESSAGING_HOST_NAME}.json"
        _atomic_write_bytes(manifest_path, payload, mode=0o644)
        installed.append(InstalledNativeMessagingManifest(browser_name=browser_name, manifest_path=manifest_path))
    return tuple(installed)


def install_browser_extension(
    *,
    home: Path | None = None,
    platform: str | None = None,
    source_dir: Path | None = None,
    extension_dir: Path | None = None,
    host_executable: Path | None = None,
    include_missing_browsers: bool = False,
) -> BrowserExtensionInstallResult:
    """Sync the unpacked MV3 extension and register its Native Messaging host manifests."""
    target_ext_dir = (
        default_user_extension_dir(home=home, platform=platform) if extension_dir is None else extension_dir
    )
    synced_dir = sync_browser_extension_dir(target_ext_dir, source_dir=source_dir)
    resolved_host = resolve_native_messaging_host_executable(
        synced_dir.parent,
        host_executable=host_executable,
    )
    manifests = install_native_messaging_manifests(
        resolved_host,
        home=home,
        platform=platform,
        include_missing=include_missing_browsers,
    )
    return BrowserExtensionInstallResult(
        extension_dir=synced_dir,
        extension_id=MINDROOM_BROWSER_EXTENSION_ID,
        host_executable=resolved_host,
        manifests=manifests,
    )


__all__ = [
    "BrowserExtensionInstallResult",
    "InstalledNativeMessagingManifest",
    "build_chrome_web_store_zip",
    "build_native_messaging_manifest",
    "bundled_browser_extension_dir",
    "bundled_browser_extension_version",
    "default_user_extension_dir",
    "detect_browser_native_messaging_dirs",
    "install_browser_extension",
    "install_native_messaging_manifests",
    "is_extension_version_outdated",
    "resolve_native_messaging_host_executable",
    "sync_browser_extension_dir",
    "sync_installed_browser_extension",
]
