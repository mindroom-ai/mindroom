"""Version gate for MindRoom-owned state, independent of individual migration receipts."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from mindroom import __version__
from mindroom.constants import kubernetes_worker_storage_subpath_prefix, resolve_session_state_root
from mindroom.logging_config import get_logger
from mindroom.path_confinement import (
    OS_NOISE_ENTRY_NAMES,
    open_directory_within_root,
    read_regular_file_within_root,
    write_file_within_root,
)
from mindroom.runtime_env_policy import KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY
from mindroom.startup_errors import PermanentStartupError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.constants import RuntimePaths

__all__ = [
    "BRIDGE_RELEASES",
    "CURRENT_STORAGE_FORMAT_VERSION",
    "MIN_SUPPORTED_STORAGE_FORMAT_VERSION",
    "STORAGE_FORMAT_FILENAME",
    "UPGRADE_GUIDE_URL",
    "FormatBridge",
    "StorageFormatError",
    "VolumeFormatStatus",
    "check_storage_format",
    "finalize_storage_format",
    "inspect_storage_format",
    "resolve_upgrade_path",
    "validate_storage_format_config",
]

CURRENT_STORAGE_FORMAT_VERSION: int = 2
MIN_SUPPORTED_STORAGE_FORMAT_VERSION: int = 0
STORAGE_FORMAT_FILENAME = "storage_format.json"
UPGRADE_GUIDE_URL = "https://docs.mindroom.chat/deployment/upgrades/#storage-format-and-upgrade-hops"

_STAMP = Path("tracking") / STORAGE_FORMAT_FILENAME
_PRIMARY_TRACKING_LOCKS = frozenset({"runtime.lock", "personal_agents.lock", "contacts.lock"})
_UPGRADE_SENTINEL = ".mindroom-storage-upgrade.json"
_PRIMARY_SENTINELS = ("matrix_state.yaml", "memory_flush_state.json", "memory_flush_state.json.tmp", _UPGRADE_SENTINEL)
_PRIMARY_DIRS = (
    "agent_state",
    "private_instances",
    "teams",
    "system",
    "team_memory",
    "encryption_keys",
    "sync_continuity",
    "knowledge_db",
    "knowledge_git",
    "knowledge_graph",
    "subagent_sessions",
    "credentials",
    "private_oauth",
    "oauth_state",
    "temporary_secrets",
    "plugins",
    "primary_runtime_scoped_credentials",
    "accounts",
    "workers",
    "control_state",
    "egress_broker",
    "mcp_gateway",
    "attachments",
    "incoming_media",
    "budgets",
    "todo",
    "call_transcripts",
    "report_publishing",
    "thread_exports",
    "desktop_bridge",
    "tool_jobs",
)
_SESSION_DIRS = ("agents", "private_instances", "teams", "system")
logger = get_logger(__name__)

type _Volume = Literal["storage", "session_storage"]
type _Status = Literal["fresh", "current", "older_supported", "too_old", "too_new", "corrupt"]


@dataclass(frozen=True)
class FormatBridge:
    """A release that can read an older format and stamp the given target format."""

    release: str
    target_version: int


BRIDGE_RELEASES: Mapping[int, FormatBridge] = MappingProxyType({})


@dataclass(frozen=True)
class VolumeFormatStatus:
    """The result of inspecting one primary or dedicated session storage root."""

    label: _Volume
    root: Path
    stamp_path: Path
    status: _Status
    format_version: int | None = None
    mindroom_version: str | None = None
    detail: str | None = None


class StorageFormatError(PermanentStartupError):
    """Storage cannot be safely opened or stamped by this MindRoom release."""

    def __init__(self, message: str, *, volumes: tuple[VolumeFormatStatus, ...] = ()) -> None:
        """Retain the failing inspections for callers that report per-volume diagnostics."""
        super().__init__(f"{message}\nSee {UPGRADE_GUIDE_URL}")
        self.volumes = volumes


def resolve_upgrade_path(
    from_version: int,
    *,
    target_version: int | None = None,
    bridges: Mapping[int, FormatBridge] | None = None,
) -> tuple[FormatBridge, ...]:
    """Return the complete chain to the target floor, or nothing if a step is missing or invalid."""
    target = MIN_SUPPORTED_STORAGE_FORMAT_VERSION if target_version is None else target_version
    releases = BRIDGE_RELEASES if bridges is None else bridges
    hops = []
    while from_version < target:
        hop = releases.get(from_version)
        if hop is None or hop.target_version <= from_version:  # Strict progress also rules out cycles.
            return ()
        hops.append(hop)
        from_version = hop.target_version
    return tuple(hops)


def validate_storage_format_config() -> None:
    """Check the release constants and ensure every unsupported older format has a bridge."""
    if (
        CURRENT_STORAGE_FORMAT_VERSION < 1
        or not 0 <= MIN_SUPPORTED_STORAGE_FORMAT_VERSION <= CURRENT_STORAGE_FORMAT_VERSION
    ):
        msg = "Expected CURRENT >= 1 and 0 <= MIN <= CURRENT for the storage format"
        raise ValueError(msg)
    for version, hop in BRIDGE_RELEASES.items():
        release = hop.release
        if not release or release != release.strip() or release.startswith(("v", "V")):
            msg = (
                f"Invalid storage format bridge release for v{version}: {release!r}. "
                "Expected a non-empty version without surrounding whitespace or a leading v/V."
            )
            raise ValueError(msg)
    for version in range(MIN_SUPPORTED_STORAGE_FORMAT_VERSION):
        hops = resolve_upgrade_path(version)
        if not hops or hops[-1].target_version > CURRENT_STORAGE_FORMAT_VERSION:
            msg = f"No valid storage format bridge from v{version} to v{MIN_SUPPORTED_STORAGE_FORMAT_VERSION}"
            raise ValueError(msg)


def _classify(version: int) -> _Status:
    if version > CURRENT_STORAGE_FORMAT_VERSION:
        return "too_new"
    if version < MIN_SUPPORTED_STORAGE_FORMAT_VERSION:
        return "too_old"
    return "current" if version == CURRENT_STORAGE_FORMAT_VERSION else "older_supported"


def _entry_mode(parent_fd: int, name: str) -> int | None:
    try:
        return os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return None


def _non_noise_entries(directory: int) -> set[str]:
    return set(os.listdir(directory)) - OS_NOISE_ENTRY_NAMES


def _dir_has_non_noise_entries(parent_fd: int, name: str, *, ignore: frozenset[str] = frozenset()) -> bool:
    mode = _entry_mode(parent_fd, name)
    if mode is None:
        return False
    if not stat.S_ISDIR(mode):
        return True
    with open_directory_within_root(parent_fd, name) as directory:
        return bool(_non_noise_entries(directory) - ignore)


def _find_state_indicator(root_fd: int, label: _Volume) -> str | None:  # noqa: C901 - ordered evidence scan
    unreadable: OSError | None = None

    def probe[T, **P](check: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T | None:
        nonlocal unreadable
        try:
            return check(*args, **kwargs)
        except OSError as exc:
            unreadable = unreadable or exc
            return None

    def find_agent_state() -> str | None:
        mode = _entry_mode(root_fd, "agents")
        if mode is None:
            return None
        if not stat.S_ISDIR(mode):
            return "agents/"
        with open_directory_within_root(root_fd, "agents") as agents:
            for name in sorted(_non_noise_entries(agents)):
                if probe(_dir_has_non_noise_entries, agents, name, ignore=frozenset({"workspace"})):
                    return f"agents/{name}"
        return None

    primary = label == "storage"
    for name in _PRIMARY_SENTINELS if primary else (_UPGRADE_SENTINEL,):
        if probe(_entry_mode, root_fd, name) is not None:
            return name
    for name in _PRIMARY_DIRS if primary else _SESSION_DIRS:
        if probe(_dir_has_non_noise_entries, root_fd, name):
            return f"{name}/"
    if primary and (match := probe(find_agent_state)) is not None:
        return match
    # An unreadable candidate only makes the volume corrupt if no positive indicator was found.
    if unreadable is not None:
        raise unreadable
    return None


def _invalid_json_constant(value: str) -> None:
    msg = f"Invalid JSON constant {value}"
    raise ValueError(msg)


def _read_stamp(directory: int) -> tuple[int, str | None] | None:
    mode = _entry_mode(directory, STORAGE_FORMAT_FILENAME)
    if mode is None:
        return None
    if not stat.S_ISREG(mode):
        msg = f"{_STAMP} must be a regular file, not a symlink or special file"
        raise ValueError(msg)
    payload = read_regular_file_within_root(directory, STORAGE_FORMAT_FILENAME, max_bytes=64 * 1024)
    data = json.loads(payload.decode("utf-8"), parse_constant=_invalid_json_constant)
    if not isinstance(data, dict) or type(version := data.get("format_version")) is not int or version < 1:
        msg = f"{_STAMP} must be a JSON object with an integer format_version >= 1"
        raise ValueError(msg)
    release = data.get("mindroom_version")
    return version, release if isinstance(release, str) and release.strip() else None


def _inspect_directory(root: Path, label: _Volume) -> VolumeFormatStatus:
    indicator = None
    with open_directory_within_root(root) as directory:
        if (mode := _entry_mode(directory, "tracking")) is not None:
            if not stat.S_ISDIR(mode):
                msg = "tracking/ must be a directory, not a symlink or special file"
                raise ValueError(msg)
            with open_directory_within_root(directory, "tracking") as tracking:
                if (stamp := _read_stamp(tracking)) is not None:
                    version, release = stamp
                    return VolumeFormatStatus(label, root, root / _STAMP, _classify(version), version, release)
                ignored = _PRIMARY_TRACKING_LOCKS if label == "storage" else frozenset()
                if _non_noise_entries(tracking) - ignored:
                    indicator = "tracking/"
        if indicator is None:
            indicator = _find_state_indicator(directory, label)
    if indicator is not None:
        return VolumeFormatStatus(label, root, root / _STAMP, _classify(0), 0, detail=indicator)
    return VolumeFormatStatus(label, root, root / _STAMP, "fresh")


def _inspect_volume(root: Path, label: _Volume, *, skip_root: Path | None = None) -> VolumeFormatStatus | None:
    try:
        root = root.expanduser()
        try:
            os.lstat(root)
        except FileNotFoundError:
            root = root.resolve()
            return None if root == skip_root else VolumeFormatStatus(label, root, root / _STAMP, "fresh")
        if not stat.S_ISDIR(root.stat().st_mode):
            return VolumeFormatStatus(label, root, root / _STAMP, "corrupt", detail="Storage root is not a directory")
        root = root.resolve(strict=True)
        return None if root == skip_root else _inspect_directory(root, label)
    except (OSError, ValueError, RuntimeError) as exc:
        return VolumeFormatStatus(label, root, root / _STAMP, "corrupt", detail=str(exc))


def inspect_storage_format(runtime_paths: RuntimePaths) -> tuple[VolumeFormatStatus, ...]:
    """Inspect the primary and any distinct session volume without creating or modifying anything."""
    root = runtime_paths.storage_root
    try:
        kubernetes_worker_storage_subpath_prefix(
            runtime_paths.env_value(KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["storage_subpath_prefix"]),
        )
    except ValueError as exc:
        return (VolumeFormatStatus("storage", root, root / _STAMP, "corrupt", detail=str(exc)),)
    primary = _inspect_volume(root, "storage")
    assert primary is not None  # No deduplication for the first volume.
    try:
        session_root = resolve_session_state_root(root, runtime_paths)
    except (OSError, RuntimeError, ValueError) as exc:
        detail = f"Cannot resolve dedicated session storage: {exc}"
        return primary, VolumeFormatStatus("session_storage", root, root / _STAMP, "corrupt", detail=detail)
    if session_root == root:
        return (primary,)
    session = _inspect_volume(session_root, "session_storage", skip_root=primary.root)
    return (primary,) if session is None else (primary, session)


def _format_failure(volume: VolumeFormatStatus) -> str:
    where = f"{volume.label} at {volume.root}"
    found = volume.format_version
    if volume.status == "too_old":
        version = "unstamped pre-v1 (v0)" if found == 0 else f"v{found}"
        minimum, current = MIN_SUPPORTED_STORAGE_FORMAT_VERSION, CURRENT_STORAGE_FORMAT_VERSION
        instructions = [
            f"{where} is at storage format {version}. MindRoom v{__version__} requires at least v{minimum} "
            f"(supports v{minimum}..v{current}).",
            "  1. Back up the storage directory.",
        ]
        hops = resolve_upgrade_path(found) if found is not None else ()
        # PyPI uses bare CalVer; GHCR keeps the release tag's leading v.
        for step, hop in enumerate(hops, start=2):
            instructions.append(
                f"  {step}. Start MindRoom v{hop.release} with your usual config and environment "
                f"(for example: uvx mindroom=={hop.release} run ... or container image tag v{hop.release}), "
                "wait for startup and any background conversions noted in the upgrade guide to finish cleanly, "
                f"confirm tracking/{STORAGE_FORMAT_FILENAME} is at v{hop.target_version} on each volume, "
                "then stop it before proceeding.",
            )
        if hops:
            instructions.append(f"  {len(hops) + 2}. Upgrade back to MindRoom v{__version__} and start normally.")
        else:
            instructions.append("  No bridge release is configured for this format. See the guide before continuing.")
        return "\n".join(instructions)
    if volume.status == "too_new":
        release = f"MindRoom v{volume.mindroom_version}" if volume.mindroom_version else None
        writer = f" (written by {release})" if release else ""
        compatible = f"a release supporting storage format v{found}"
        upgrade = f"{release} (or {compatible})" if release else compatible
        return (
            f"{where} has storage format v{found}{writer}. MindRoom v{__version__} only supports up to "
            f"v{CURRENT_STORAGE_FORMAT_VERSION}.\n"
            f"  Upgrade to {upgrade}, or restore a backup taken before upgrading storage to v{found}.\n"
            "  Downgrading in place is not supported."
        )
    return (
        f"{where} failed storage format validation: {volume.detail}\n"
        f"  Do not delete or manually forge {STORAGE_FORMAT_FILENAME}. Fix permissions or symlinks, "
        "or restore from a known-good backup."
    )


def _check(statuses: tuple[VolumeFormatStatus, ...]) -> None:
    failures = tuple(v for v in statuses if v.status in {"too_old", "too_new", "corrupt"})
    if failures:
        message = "MindRoom cannot start with this storage:\n\n" + "\n\n".join(map(_format_failure, failures))
        raise StorageFormatError(message, volumes=failures)


def _stamp(volume: VolumeFormatStatus, *, initial: bool) -> VolumeFormatStatus:
    payload = {
        "format_version": CURRENT_STORAGE_FORMAT_VERSION,
        "mindroom_version": __version__,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    try:
        write_file_within_root(volume.root, _STAMP, (json.dumps(payload, indent=2) + "\n").encode(), file_mode=0o644)
    except OSError as exc:
        msg = (
            f"Could not write {volume.label} format stamp at {volume.stamp_path}: {exc}\nFix storage access and retry."
        )
        raise StorageFormatError(msg) from exc
    logger.info(
        "storage_format_stamped",
        volume=volume.label,
        path=str(volume.stamp_path),
        format_version=CURRENT_STORAGE_FORMAT_VERSION,
        **({"initial": True} if initial else {"previous_version": volume.format_version}),
    )
    return replace(
        volume,
        status="current",
        format_version=CURRENT_STORAGE_FORMAT_VERSION,
        mindroom_version=__version__,
        detail=None,
    )


def check_storage_format(runtime_paths: RuntimePaths) -> tuple[VolumeFormatStatus, ...]:
    """Inspect all volumes and refuse incompatible storage without writing anything."""
    statuses = inspect_storage_format(runtime_paths)
    _check(statuses)
    return statuses


def finalize_storage_format(
    runtime_paths: RuntimePaths,
    *,
    blockers: Sequence[str] = (),
    initial_statuses: Sequence[VolumeFormatStatus] = (),
) -> tuple[VolumeFormatStatus, ...]:
    """Stamp converged volumes once startup migrations and journal imports have finished."""
    statuses = inspect_storage_format(runtime_paths)
    fresh_roots = {v.root for v in (initial_statuses or statuses) if v.status == "fresh"}
    # Startup itself can create state on a fresh volume. At a raised floor that state is not legacy v0.
    # This exception is only for unstamped state, never an incompatible or unreadable stamp.
    _check(tuple(v for v in statuses if not (v.root in fresh_roots and v.format_version == 0)))
    if all(v.status == "current" for v in statuses):
        return statuses
    if blockers:
        logger.warning(
            "storage_format_stamp_withheld",
            blockers=list(blockers),
            volumes=[str(v.root) for v in statuses if v.status != "current"],
            target_version=CURRENT_STORAGE_FORMAT_VERSION,
        )
        return statuses
    return tuple(_stamp(v, initial=v.root in fresh_roots) if v.status != "current" else v for v in statuses)


validate_storage_format_config()
