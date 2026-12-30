"""The storage gate detects only runtime state and never mutates an incompatible volume."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import stat
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from structlog.testing import capture_logs
from typer.testing import CliRunner

from mindroom import __version__, constants, path_confinement, storage_format
from mindroom.cli.main import app
from mindroom.config.agent import AgentConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths, resolve_session_state_root
from mindroom.database_runtime import clear_pinned_database_settings, pin_database_settings
from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.orchestration import storage_preparation
from mindroom.orchestration.storage_preparation import prepare_configured_storage, prepare_runtime_storage
from mindroom.orchestrator import main
from mindroom.path_confinement import LinuxMount
from mindroom.private_storage.legacy_private_storage import migrate_private_storage
from mindroom.session_storage import agent_storage
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.startup_errors import PermanentStartupError
from mindroom.storage_format import (
    CURRENT_STORAGE_FORMAT_VERSION,
    STORAGE_FORMAT_FILENAME,
    UPGRADE_GUIDE_URL,
    FormatBridge,
    StorageFormatError,
    check_storage_format,
    finalize_storage_format,
    inspect_storage_format,
    resolve_upgrade_path,
    validate_storage_format_config,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

_STAMP = f"tracking/{STORAGE_FORMAT_FILENAME}"


def _paths(root: Path, session_root: Path | None = None, *, scratch_prefix: str | None = None) -> RuntimePaths:
    overrides: dict[str, str] = {}
    if session_root is not None:
        overrides["MINDROOM_SESSION_STORAGE_PATH"] = str(session_root)
    if scratch_prefix is not None:
        overrides["MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX"] = scratch_prefix
    return resolve_runtime_paths(config_path=root.parent / "config.yaml", storage_path=root, process_env=overrides)


def _alias_stat(monkeypatch: pytest.MonkeyPatch, alias: Path, target: Path) -> None:
    original = Path.stat

    def bind_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        return original(target if path == alias else path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", bind_stat)


def _write(path: Path, content: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _stamp(root: Path, version: int, **extra: object) -> Path:
    return _write(root / _STAMP, json.dumps({"format_version": version, **extra}).encode())


@pytest.mark.parametrize("prefix", ["agent_state", "agent_state/private_instances", "tracking", "../workers"])
def test_storage_gate_rejects_unsafe_kubernetes_scratch_without_a_session_override(tmp_path: Path, prefix: str) -> None:
    """Reject mount plans that expose primary storage before running any upgrade migrations."""
    root = tmp_path / "storage"
    paths = _paths(root, scratch_prefix=prefix)
    with pytest.raises(StorageFormatError, match="MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX"):
        check_storage_format(paths)
    assert not root.exists()


@pytest.mark.parametrize("prefix", ["", " \t"])
def test_blank_kubernetes_scratch_does_not_reserve_entire_volume(tmp_path: Path, prefix: str) -> None:
    """An empty override uses workers/, not the PVC root."""
    root = tmp_path / "storage"
    dedicated = root / "session-volume"
    paths = _paths(root, dedicated, scratch_prefix=prefix)
    assert check_storage_format(paths)[1].root == dedicated
    assert resolve_session_state_root(root, paths) == dedicated


def test_nested_session_volume_remains_valid_when_runtime_lock_creates_the_primary(tmp_path: Path) -> None:
    """A nested session directory outside the worker trees is valid before and after startup takes the lock."""
    root = tmp_path / "storage"
    session_root = root / "session-volume"
    paths = _paths(root, session_root)
    assert not root.exists()
    assert check_storage_format(paths)[1].root == session_root
    lock = try_exclusive_file_lock(root / "tracking/runtime.lock")
    assert lock is not None
    try:
        for _ in range(2):
            assert check_storage_format(paths)[1].root == session_root
            assert (
                resolve_session_state_root(root / "agent_state/agents/example", paths)
                == session_root / "agents/example"
            )
            session_root.mkdir(exist_ok=True)
    finally:
        release_file_lock(lock)


@pytest.mark.parametrize(
    "suffix",
    [".", "agents/example", "private_instances/scope", "workers/job", "scratch/jobs/job", "session-volume"],
)
def test_session_volume_projects_alternate_pvc_paths_back_to_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    """Even a not-yet-created worker mount is unsafe through a second mount of the PVC."""
    root = tmp_path / "storage"
    root.mkdir()
    alternate = tmp_path / "same-pvc"
    alternate.mkdir()
    session_root = alternate / suffix
    paths = _paths(root, session_root, scratch_prefix="scratch/jobs")
    _alias_stat(monkeypatch, alternate, root)
    if suffix == "session-volume":
        assert check_storage_format(paths)[1].root == session_root
    else:
        with pytest.raises(StorageFormatError, match="must not be the storage root or overlap"):
            check_storage_format(paths)
        with pytest.raises(ValueError, match="must not be the storage root or overlap"):
            resolve_session_state_root(root, paths)


@pytest.mark.parametrize("alias_of", ["worker-mount", "worker-mount-parent"])
def test_dual_mount_identity_rejects_an_overlapping_session_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias_of: str,
) -> None:
    """Compare volume endpoints with both sets of ancestors, not just path spellings or symlink targets."""
    root = tmp_path / "storage"
    worker = root / "scratch/jobs"
    worker.mkdir(parents=True)
    mount = tmp_path / "same-pvc"
    sessions = mount if alias_of == "worker-mount-parent" else mount / "session-volume"
    sessions.mkdir(parents=True)
    paths = _paths(root, sessions, scratch_prefix="scratch/jobs")
    _alias_stat(monkeypatch, mount, worker.parent if alias_of == "worker-mount-parent" else worker)
    with pytest.raises(StorageFormatError, match="overlap a worker mount by filesystem identity"):
        check_storage_format(paths)
    with pytest.raises(ValueError, match="overlap a worker mount by filesystem identity"):
        resolve_session_state_root(root / "agent_state/agents/example", paths)


@pytest.mark.parametrize(
    ("backing", "device", "rejected"),
    [
        ("/", "8:1", True),
        ("/agents/code/workspace", "8:1", True),
        ("/scratch/jobs/new-worker", "8:1", True),
        ("/sandbox/worker", "8:2", True),
        ("/session-volume", "8:1", False),
        ("/agents/code/workspace", "8:3", False),
    ],
)
def test_session_volume_checks_bind_mount_backing_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backing: str,
    device: str,
    rejected: bool,
) -> None:
    """A descendant bind mount may expose writable state without sharing endpoint inodes."""
    root = tmp_path / "storage"
    sessions = tmp_path / "session_state"
    paths = _paths(root, sessions, scratch_prefix="scratch/jobs")
    # A later entry wins at the same mountpoint. The deepest mount still wins over its ancestors.
    mounts = [
        LinuxMount("8:1", Path("/"), root),
        LinuxMount("8:2", Path("/sandbox"), root / "sandbox-runner"),
        LinuxMount("8:3", Path("/"), sessions),
        LinuxMount(device, Path(backing), sessions),
        LinuxMount("8:4", Path("/"), tmp_path),
    ]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(constants, "linux_mounts", lambda: mounts)
    state = root / "agent_state/agents/code"
    if rejected:
        message = "MINDROOM_SESSION_STORAGE_PATH must not overlap a worker mount by filesystem identity"
        with pytest.raises(StorageFormatError, match=message):
            check_storage_format(paths)
        with pytest.raises(ValueError, match=message):
            resolve_session_state_root(state, paths)
    else:
        assert check_storage_format(paths)[1].root == sessions
        assert resolve_session_state_root(state, paths) == sessions / "agents/code"


@pytest.mark.parametrize("nested_under", ["worker", "sessions", "both", "sessions-over-primary"])
def test_session_volume_checks_descendant_mounts_in_both_trees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nested_under: str,
) -> None:
    """A mount nested below either tree may make an otherwise disjoint volume overlap."""
    root = tmp_path / "storage"
    worker = root / "agents/code/workspace"
    project = tmp_path / "projects/code"
    sessions = project / "session-state"
    mounts = [LinuxMount("8:1", Path("/"), root), LinuxMount("8:2", Path("/"), project)]
    if nested_under == "worker":
        mounts.append(LinuxMount("8:2", Path("/"), worker))
    elif nested_under == "sessions":
        mounts.append(LinuxMount("8:1", Path("/agents/code/workspace"), sessions / "nested"))
    elif nested_under == "both":
        mounts.extend(
            [
                LinuxMount("8:3", Path("/shared"), worker),
                LinuxMount("8:3", Path("/shared/state"), sessions / "nested"),
            ],
        )
    else:
        mounts.append(LinuxMount("8:1", Path("/"), sessions / "nested"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(constants, "linux_mounts", lambda: mounts)
    paths = _paths(root, sessions)

    with pytest.raises(StorageFormatError, match="overlap a worker mount by filesystem identity"):
        check_storage_format(paths)
    with pytest.raises(ValueError, match="overlap a worker mount by filesystem identity"):
        resolve_session_state_root(root / "agent_state/agents/code", paths)


def test_session_volume_mount_check_reruns_only_for_a_changed_mount_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated lookups reuse the comparison, and a mount that appears later is still caught."""
    root = tmp_path / "storage"
    worker = root / "agents/code/workspace"
    project = tmp_path / "projects/code"
    sessions = project / "session-state"
    mounts = [LinuxMount("8:1", Path("/"), root), LinuxMount("8:2", Path("/"), project)]
    comparisons = 0
    real_mount_tree_backings = path_confinement.mount_tree_backings

    def counting_mount_tree_backings(*args: object) -> list[tuple[str, Path]]:
        nonlocal comparisons
        comparisons += 1
        return real_mount_tree_backings(*args)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(constants, "linux_mounts", lambda: list(mounts))
    # The overlap check calls the name constants imported, so patch it there.
    monkeypatch.setattr("mindroom.constants.mount_tree_backings", counting_mount_tree_backings)
    paths = _paths(root, sessions)
    state = root / "agent_state/agents/code"

    first = resolve_session_state_root(state, paths)
    after_first = comparisons
    assert resolve_session_state_root(state, paths) == first
    assert comparisons == after_first

    mounts.append(LinuxMount("8:2", Path("/"), worker))
    with pytest.raises(ValueError, match="overlap a worker mount by filesystem identity"):
        resolve_session_state_root(state, paths)


def _set_floor(monkeypatch: pytest.MonkeyPatch, minimum: int = 1, *, current: int = 1) -> None:
    monkeypatch.setattr(storage_format, "CURRENT_STORAGE_FORMAT_VERSION", current)
    monkeypatch.setattr(storage_format, "MIN_SUPPORTED_STORAGE_FORMAT_VERSION", minimum)
    monkeypatch.setattr(storage_format, "BRIDGE_RELEASES", {0: FormatBridge("2026.12.300", 1)})


def test_bridge_config_and_two_hop_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Walk the published bridge hops in order; a fresh volume does not need them."""
    validate_storage_format_config()
    assert resolve_upgrade_path(0) == ()  # PR 1 accepts v0 directly.
    _set_floor(monkeypatch)
    validate_storage_format_config()
    first = FormatBridge("2026.12.300", 1)
    assert resolve_upgrade_path(0) == (first,)
    _set_floor(monkeypatch, 2, current=2)
    second = FormatBridge("2027.1.20", 2)
    monkeypatch.setattr(storage_format, "BRIDGE_RELEASES", {0: first, 1: second})
    validate_storage_format_config()
    assert resolve_upgrade_path(0) == (first, second)
    paths = _paths(tmp_path / "data")
    _write(paths.storage_root / "matrix_state.yaml")
    with pytest.raises(PermanentStartupError) as caught:
        finalize_storage_format(paths)
    message = str(caught.value)
    for text in (str(paths.storage_root), "unstamped pre-v1 (v0)", "requires at least v2", UPGRADE_GUIDE_URL):
        assert text in message
    backup, first_hop, second_hop, upgrade = [line.strip() for line in message.splitlines() if line.startswith("  ")]
    assert backup.startswith("1. Back up")
    for step, line, hop in ((2, first_hop, first), (3, second_hop, second)):
        assert line.startswith(f"{step}. Start MindRoom v{hop.release} with your usual config and environment")
        assert f"uvx mindroom=={hop.release} run ..." in line
        assert f"container image tag v{hop.release}" in line
        assert (
            "wait for startup and any background conversions noted in the upgrade guide to finish cleanly, "
            f"confirm tracking/storage_format.json is at v{hop.target_version} on each volume, "
            "then stop it before proceeding."
        ) in line
        assert "`" not in line
    assert upgrade.startswith("4. Upgrade back")
    assert not (paths.storage_root / _STAMP).exists()
    paths = _paths(tmp_path / "new")
    assert finalize_storage_format(paths)[0].format_version == 2


@pytest.mark.parametrize("hops", [{}, {0: 1}, {0: 1, 1: 0}, {0: 0}, {0: 3, 1: 2}])
def test_invalid_bridge_config(monkeypatch: pytest.MonkeyPatch, hops: dict[int, int]) -> None:
    """Refuse missing, looping, non-progressing, and overshooting bridge chains."""
    _set_floor(monkeypatch, 2, current=2)
    monkeypatch.setattr(
        storage_format,
        "BRIDGE_RELEASES",
        {v: FormatBridge("2026.12.300", hop) for v, hop in hops.items()},
    )
    with pytest.raises(ValueError, match="No valid storage format bridge"):
        validate_storage_format_config()


@pytest.mark.parametrize("release", ["", " ", " 2026.12.300", "2026.12.300 ", "v2026.12.300", "V2026.12.300"])
def test_invalid_bridge_release_at_zero_floor(monkeypatch: pytest.MonkeyPatch, release: str) -> None:
    """Even bridges that are not needed yet must use a bare release version."""
    _set_floor(monkeypatch, 0)
    monkeypatch.setattr(storage_format, "BRIDGE_RELEASES", {0: FormatBridge(release, 1)})
    with pytest.raises(ValueError, match="Invalid storage format bridge release for v0"):
        validate_storage_format_config()


@pytest.mark.parametrize(("current", "minimum"), [(0, 0), (1, -1), (1, 2)])
def test_invalid_version_bounds(monkeypatch: pytest.MonkeyPatch, current: int, minimum: int) -> None:
    """The floor cannot exceed the current version or go below v0."""
    _set_floor(monkeypatch, minimum, current=current)
    with pytest.raises(ValueError, match="CURRENT >= 1"):
        validate_storage_format_config()


def test_fresh_ignores_noise_workspaces_and_non_state(tmp_path: Path) -> None:
    """The root can share a directory with config, operator files, and prepared workspaces."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "data" / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={},
    )
    root = paths.storage_root
    assert root == paths.config_dir
    assert check_storage_format(paths)[0].status == "fresh"
    assert not root.exists()
    root.mkdir()
    assert inspect_storage_format(paths)[0].status == "fresh"
    for directory in ("lost+found", "credentials"):
        (root / directory).mkdir()
    for name in (
        ".DS_Store",
        "logs/runtime.log",
        "tracking/runtime.lock",
        "tracking/.gitkeep",
        "teams/.keep",
        "avatars/operator.png",
        "tracking/personal_agents.lock",
        "tracking/contacts.lock",
        "agents/mind/workspace/task.md",
        "agents/mind/Thumbs.db",
        "agents/.DS_Store",
        "config.yaml",
        ".env",
        "local/file",
        "skills/skill.md",
        "shared_directories/data",
        "user-file.txt",
    ):
        _write(root / name)
    assert check_storage_format(paths)[0].status == "fresh"
    assert not (root / _STAMP).exists()


@pytest.mark.parametrize(
    "indicator",
    [
        "matrix_state.yaml",
        "memory_flush_state.json",
        "memory_flush_state.json.tmp",
        ".mindroom-storage-upgrade.json",
        "tracking/state.json",
        "agents/mind/sessions/db",
        "agents/stray-file",
        "credentials/record.json",
        "knowledge_db/a",
        "sync_continuity/agent.json",
        "attachments/record.json",
        "tool_jobs/job.json",
        "private_instances/scope/owner.json",
        "oauth_state/a",
        "temporary_secrets/a",
        "plugins/plugin.py",
        "primary_runtime_scoped_credentials/a",
        "accounts/a",
    ],
)
def test_primary_state_is_unstamped_v0(tmp_path: Path, indicator: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A positive MindRoom state indicator is enough to distinguish an existing volume."""
    paths = _paths(tmp_path / "data")
    _write(paths.storage_root / indicator)
    [volume] = inspect_storage_format(paths)
    assert (volume.status, volume.format_version) == ("older_supported", 0)
    assert volume.detail
    assert indicator.startswith(volume.detail)
    assert not volume.stamp_path.exists()
    _set_floor(monkeypatch)
    with pytest.raises(StorageFormatError, match="unstamped pre-v1"):
        check_storage_format(paths)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_unreadable_indicator_is_corrupt_only_without_known_state(tmp_path: Path) -> None:
    """An unreadable retired agent cannot hide a known v0 root or be treated as a fresh install."""
    paths = _paths(tmp_path / "data")
    paths.storage_root.mkdir()
    link = paths.storage_root / "attachments"
    link.symlink_to(tmp_path / "not-mounted")
    assert inspect_storage_format(paths)[0].status == "older_supported"
    link.unlink()
    retired = paths.storage_root / "agents" / "retired"
    retired.mkdir(parents=True)
    retired.chmod(0)
    try:
        with pytest.raises(StorageFormatError, match="Permission denied"):
            finalize_storage_format(paths)
        assert not (paths.storage_root / _STAMP).exists()
        # The scan reaches this sibling even though the first agent could not be listed.
        _write(paths.storage_root / "agents" / "zebra" / "sessions" / "state.db")
        assert inspect_storage_format(paths)[0].status == "older_supported"
    finally:
        retired.chmod(0o700)


@pytest.mark.parametrize(
    "indicator",
    [
        "agents/mind",
        "teams/crew",
        "private_instances/scope",
        "system/usage",
        "tracking/runtime.lock",
        ".mindroom-storage-upgrade.json",
    ],
)
def test_session_volume_has_its_own_indicators(tmp_path: Path, indicator: str) -> None:
    """An independent session volume remains v0 until its startup migrations complete."""
    session = tmp_path / "sessions"
    paths = _paths(tmp_path / "data", session)
    _write(session / indicator)
    primary, dedicated = check_storage_format(paths)
    assert (primary.label, primary.status) == ("storage", "fresh")
    assert (dedicated.label, dedicated.status, dedicated.format_version) == ("session_storage", "older_supported", 0)
    assert not (session / _STAMP).exists()
    assert finalize_storage_format(paths)[1].status == "current"
    assert (session / _STAMP).is_file()


def test_symlinked_primary_mount_root_is_canonicalized(tmp_path: Path) -> None:
    """Inspect and stamp through an operator-chosen symlink for the trusted primary root."""
    root = tmp_path / "data"
    root.mkdir()
    mount = tmp_path / "mount"
    mount.symlink_to(root, target_is_directory=True)
    [volume] = finalize_storage_format(_paths(mount))
    assert volume.root == root
    assert volume.status == "current"
    assert volume.stamp_path == root / _STAMP


@pytest.mark.parametrize("is_session", [False, True])
@pytest.mark.parametrize("kind", ["dangling", "regular", "loop"])
def test_configured_invalid_root_is_not_a_fresh_volume(tmp_path: Path, is_session: bool, kind: str) -> None:
    """Exercise real path resolution so it cannot hide an invalid configured root."""
    bad = tmp_path / "bad"
    if kind == "regular":
        bad.touch()
    else:
        bad.symlink_to(bad if kind == "loop" else tmp_path / "missing")
    paths = _paths(tmp_path / "data", bad) if is_session else _paths(bad)
    volume = inspect_storage_format(paths)[-1]
    assert volume.status == "corrupt"
    assert volume.label == ("session_storage" if is_session else "storage")
    with pytest.raises(StorageFormatError, match="failed storage format validation"):
        finalize_storage_format(paths)
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("kind", ["tracking-link", "tracking-file", "stamp-link", "fifo", "directory"])
def test_unsafe_stamp_paths_fail_closed(tmp_path: Path, kind: str) -> None:
    """Refuse links and special files at either component, without replacing them."""
    root = tmp_path / "data"
    tracking = root / "tracking"
    path = root / _STAMP
    tracking.parent.mkdir()
    outside = tmp_path / "outside"
    payload = b'{"format_version": 1}'
    if kind == "tracking-link":
        tracking.symlink_to(outside, target_is_directory=True)
        _write(outside / STORAGE_FORMAT_FILENAME, payload)
    elif kind == "tracking-file":
        tracking.touch()
        path = tracking
    else:
        tracking.mkdir()
        if kind == "stamp-link":
            path.symlink_to(_write(outside, payload))
        elif kind == "fifo":
            os.mkfifo(path)
        else:
            path.mkdir()
    before = path.lstat()
    with pytest.raises(StorageFormatError, match=r"must be a (regular file|directory)"):
        finalize_storage_format(_paths(root))
    assert path.lstat() == before


@pytest.mark.parametrize(
    "data",
    [
        b"\xff",
        b"{",
        b"[]",
        b"{}",
        b'{"format_version": true}',
        b'{"format_version": 0}',
        b'{"format_version": "1"}',
        b'{"format_version": 1.0}',
        b'{"format_version": null}',
        b'{"format_version": 1, "extra": NaN}',
        b" " * (64 * 1024 + 1),
    ],
    ids=["utf8", "syntax", "array", "missing", "bool", "zero", "string", "float", "null", "nan", "oversized"],
)
def test_malformed_stamp_is_not_replaced(tmp_path: Path, data: bytes) -> None:
    """Read a bounded, strict UTF-8 JSON object with a positive integer version."""
    paths = _paths(tmp_path / "data")
    stamp = _write(paths.storage_root / _STAMP, data)
    [volume] = inspect_storage_format(paths)
    assert volume.status == "corrupt"
    assert volume.format_version is None
    with pytest.raises(StorageFormatError, match="Do not delete or manually forge"):
        finalize_storage_format(paths)
    assert stamp.read_bytes() == data


def test_split_volumes_report_all_failures_before_any_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An incompatible or unreadable volume prevents initializing its peer."""
    root, session = tmp_path / "data", tmp_path / "sessions"
    paths = _paths(root, session)
    stamp = _stamp(session, 3, mindroom_version=False, updated_at=[], future={"any": "value"})
    assert inspect_storage_format(paths)[1].status == "too_new"
    assert inspect_storage_format(paths)[1].mindroom_version is None
    with pytest.raises(StorageFormatError, match="release supporting storage format v3"):
        finalize_storage_format(paths)
    assert not root.exists()
    _set_floor(monkeypatch)
    _write(root / "matrix_state.yaml")
    _stamp(session, 2, mindroom_version="2027.1.99")
    before = stamp.read_bytes()
    with pytest.raises(StorageFormatError) as caught:
        finalize_storage_format(paths, blockers=("does not mask a failed gate",))
    message = str(caught.value)
    for text in (
        "storage at",
        "session_storage at",
        "2026.12.300",
        "Upgrade to MindRoom v2027.1.99",
        "Downgrading in place",
        UPGRADE_GUIDE_URL,
    ):
        assert text in message
    assert len(caught.value.volumes) == 2
    assert stamp.read_bytes() == before
    assert not (root / _STAMP).exists()
    _stamp(root, 1)
    stamp.unlink()
    _write(session / "agents/mind/sessions.db")
    with pytest.raises(StorageFormatError, match=r"session_storage at.*unstamped pre-v1"):
        check_storage_format(paths)


def test_stamp_lifecycle_waits_for_blockers_and_never_rewrites_current(tmp_path: Path) -> None:
    """Keep an existing volume at v0 until convergence, and leave v1 stamps immutable."""
    paths = _paths(tmp_path / "data", tmp_path / "sessions")
    root = paths.storage_root
    _write(root / "matrix_state.yaml")
    initial = check_storage_format(paths)
    existing, fresh = initial
    assert (existing.status, fresh.status) == ("older_supported", "fresh")
    assert not any(v.stamp_path.exists() for v in initial)
    # Startup writes state on the once-fresh session volume before the final gate.
    _write(fresh.root / "tracking" / "conversion.json")
    with capture_logs() as logs:
        finalize_storage_format(paths, blockers=("pending test migration",), initial_statuses=initial)
        assert not any(v.stamp_path.exists() for v in initial)
        assert logs[-1]["event"] == "storage_format_stamp_withheld"
        assert logs[-1]["volumes"] == [str(root), str(fresh.root)]
        converted, initialized = finalize_storage_format(paths, initial_statuses=initial)
        assert (converted.status, initialized.status) == ("current", "current")
        assert logs[-2]["previous_version"] == 0
        assert logs[-1]["initial"] is True
        stat_before = fresh.stamp_path.stat()
        assert finalize_storage_format(paths, blockers=("not relevant",)) == (converted, initialized)
        assert [entry["event"] for entry in logs] == [
            "storage_format_stamp_withheld",
            "storage_format_stamped",
            "storage_format_stamped",
        ]
    raw = converted.stamp_path.read_bytes()
    payload = json.loads(raw)
    assert raw.endswith(b"\n")
    assert stat.S_IMODE(converted.stamp_path.stat().st_mode) == 0o644
    assert (payload["format_version"], payload["mindroom_version"]) == (CURRENT_STORAGE_FORMAT_VERSION, __version__)
    assert payload["updated_at"].endswith("Z")
    assert datetime.fromisoformat(payload["updated_at"]).tzinfo == UTC
    assert fresh.stamp_path.stat().st_mtime_ns == stat_before.st_mtime_ns


def test_stamp_write_failure_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn write failures into startup diagnostics naming the failed stamp path."""
    paths = _paths(tmp_path / "data")
    monkeypatch.setattr(storage_format, "write_file_within_root", Mock(side_effect=OSError("disk full")))
    with pytest.raises(
        StorageFormatError,
        match=r"Could not write storage format stamp at .*storage_format.json: disk full",
    ):
        finalize_storage_format(paths)
    assert not (paths.storage_root / _STAMP).exists()


@pytest.mark.asyncio
async def test_startup_gate_runs_before_migrations_probe_and_lock(tmp_path: Path) -> None:
    """A bad tracking path never reaches the migration or the writer that takes the lock."""
    paths = _paths(tmp_path / "data")
    outside = tmp_path / "outside"
    outside.mkdir()
    paths.storage_root.mkdir()
    (paths.storage_root / "tracking").symlink_to(outside, target_is_directory=True)
    probe = AsyncMock()
    with pytest.raises(StorageFormatError):
        await prepare_runtime_storage(paths, before_conversion=probe)
    probe.assert_not_called()
    with pytest.raises(StorageFormatError):
        await main("INFO", paths, api=False)
    assert not list(outside.iterdir())
    assert not (paths.storage_root / "credentials").exists()


def test_cli_run_refuses_storage_before_setup_or_pairing(tmp_path: Path) -> None:
    """A noninteractive first-run must not create config on incompatible storage."""
    root = tmp_path / "data"
    stamp = _stamp(root, 99)
    before = stamp.read_bytes()
    cfg = tmp_path / "missing" / "config.yaml"
    result = CliRunner().invoke(
        app,
        ["run", "--config", str(cfg), "--storage-path", str(root), "--provider", "anthropic"],
    )
    assert result.exit_code == 1, result.output
    assert "has storage format v99" in result.output
    assert not cfg.parent.exists()
    assert list(root.iterdir()) == [stamp.parent]
    assert stamp.read_bytes() == before


@pytest.mark.parametrize(
    ("kind", "description", "code"),
    [
        ("fresh", "fresh (will initialize as v2", 0),
        ("current", "v2 (current)", 0),
        ("v0", "v0 (will be stamped to v2 once startup migrations converge", 0),
        ("too_old", "unstamped pre-v1 (v0)", 1),
        ("too_new", "has storage format v99", 1),
        ("corrupt", "failed storage format validation", 1),
    ],
)
def test_doctor_reports_format_and_does_not_touch_incompatible_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    description: str,
    code: int,
) -> None:
    """Report status using the public CLI with a stub for the Matrix network boundary."""
    root = tmp_path / "data"
    cfg = _write(tmp_path / "config.yaml", b"agents: {}\nmemory:\n  backend: none\n")
    if kind == "current":
        _stamp(root, CURRENT_STORAGE_FORMAT_VERSION)
    elif kind == "too_new":
        _stamp(root, 99)
    elif kind == "corrupt":
        _write(root / _STAMP, b"{")
    elif kind in {"too_old", "v0"}:
        _write(root / "matrix_state.yaml", b"{}")
        if kind == "too_old":
            _set_floor(monkeypatch)
    before = sorted(root.rglob("*"))
    monkeypatch.setattr(httpx, "get", Mock(return_value=httpx.Response(200, json={"versions": ["v1.11"]})))
    result = CliRunner().invoke(app, ["doctor", "--config", str(cfg), "--storage-path", str(root)])
    assert result.exit_code == code, result.output
    assert description in result.output
    if code:
        assert UPGRADE_GUIDE_URL in result.output
        assert sorted(root.rglob("*")) == before
        assert not (root / "credentials").exists()
    elif kind == "v0":
        assert "1 warning" in result.output
        assert not (root / _STAMP).exists()


def test_doctor_reports_live_storage_format_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor reports the active format version, even if its first invocation sees an override."""
    config = _write(tmp_path / "config.yaml", b"agents: {}\nmemory:\n  backend: none\n")
    monkeypatch.setattr(httpx, "get", Mock(return_value=httpx.Response(200, json={"versions": ["v1.11"]})))
    runner = CliRunner()
    args = ["doctor", "--config", str(config), "--storage-path", str(tmp_path / "data")]
    override = CURRENT_STORAGE_FORMAT_VERSION + 1
    with monkeypatch.context() as patched:
        patched.setattr(storage_format, "CURRENT_STORAGE_FORMAT_VERSION", override)
        overridden = runner.invoke(app, args)
    restored = runner.invoke(app, args)

    assert overridden.exit_code == 0, overridden.output
    assert restored.exit_code == 0, restored.output
    assert f"fresh (will initialize as v{override} " in overridden.output
    assert f"fresh (will initialize as v{CURRENT_STORAGE_FORMAT_VERSION} " in restored.output


@pytest.mark.asyncio
async def test_fresh_split_startup_does_not_stamp_before_finalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither startup preflight nor private volume validation can create storage stamps."""
    paths = _paths(tmp_path / "data", tmp_path / "sessions")
    initial = check_storage_format(paths)

    async def check_mount_before_migrating(runtime_paths: RuntimePaths) -> None:
        assert not any(v.root.exists() for v in initial)
        await migrate_private_storage(runtime_paths)
        assert not initial[1].root.exists()

    monkeypatch.setattr(storage_preparation, "migrate_private_storage", check_mount_before_migrating)
    assert not await prepare_runtime_storage(paths)
    assert not any(v.stamp_path.exists() for v in initial)
    assert [v.status for v in finalize_storage_format(paths, initial_statuses=initial)] == ["current", "current"]


@pytest.fixture
def postgres_storage_config(monkeypatch: pytest.MonkeyPatch) -> Config:
    """Exercise filesystem preparation with PostgreSQL connectivity stubbed at its boundary."""
    monkeypatch.setattr(agent_storage, "get_postgres_backend", Mock())
    return Config(
        agents={"code": AgentConfig(display_name="Code")},
        session_storage=StoreDatabaseConfig(backend="postgres"),
    )


async def _prepare_postgres_storage(paths: RuntimePaths, config: Config) -> tuple[str, ...]:
    paths = replace(paths, env_file_values={"MINDROOM_DATABASE_URL": "postgresql://db.invalid/mindroom"})

    async def pin_config() -> None:
        pin_database_settings(config, paths)

    try:
        initial_statuses = check_storage_format(paths)
        completed_conversations: set[Path] = set()
        before = await prepare_runtime_storage(
            paths,
            before_conversion=pin_config,
            initial_statuses=initial_statuses,
            completed_conversations=completed_conversations,
        )
        after = await prepare_configured_storage(
            paths,
            config,
            initial_statuses=initial_statuses,
            completed_conversations=completed_conversations,
        )
    finally:
        clear_pinned_database_settings(paths)
    return (*before, *after)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_version", "session_version"),
    [(2, None), (2, 1), (1, 2), (2, 2)],
    ids=["shared-v2", "older-session", "older-primary", "split-v2"],
)
async def test_postgres_startup_skips_only_the_sweeps_on_converged_volumes(
    tmp_path: Path,
    postgres_storage_config: Config,
    primary_version: int,
    session_version: int | None,
) -> None:
    """The resolved session volume controls both sweeps, never the Postgres preflight."""
    primary = tmp_path / "data"
    session = tmp_path / "sessions" if session_version is not None else None
    paths = _paths(primary, session)
    _stamp(primary, primary_version)
    if session is not None and session_version is not None:
        _stamp(session, session_version)
    with (
        patch.object(storage_preparation, "migrate_knowledge_index_state") as knowledge,
        patch.object(storage_preparation, "migrate_docker_worker_metadata") as docker,
        patch.object(storage_preparation, "retire_state_root_worker_mounts") as retire_mounts,
        patch.object(storage_preparation, "migrate_conversation_storage") as pre_sweep,
        patch.object(agent_storage, "migrate_configured_conversation_storage") as post_sweep,
        patch.object(agent_storage, "get_postgres_backend") as postgres,
    ):
        assert not await _prepare_postgres_storage(paths, postgres_storage_config)
    assert knowledge.await_count == docker.call_count == int(primary_version < 2)
    assert pre_sweep.await_count == post_sweep.await_count == int(session_version == 1)
    retire_mounts.assert_called_once()
    postgres.assert_called_once()
    assert postgres.call_args.kwargs == {"verify": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_ledger", [False, True])
async def test_postgres_startup_stamps_storage_without_pending_sqlite_conversions(
    tmp_path: Path,
    postgres_storage_config: Config,
    *,
    retained_ledger: bool,
) -> None:
    """Fresh volumes and volumes with current or retired cursors can be stamped."""
    root, sessions = tmp_path / "data", tmp_path / "sessions"
    paths = _paths(root, sessions)
    graph_progress = root / "knowledge_graph" / "ingestion"
    retired = graph_progress / "kg_73840b33d9c5004c75e430fc.json"
    retired_progress = b'{"sessions":{"session":{"markers":{"conversation":[1,"run",0]}}}}'
    if retained_ledger:
        create_agent_state_storage("code", sessions / "agents" / "code")
        _write(root / "tracking" / "memory_auto_flush.json", b'{"scopes":{"agents/code":{"session":{"seq":1}}}}')
        graph = graph_scope("code", postgres_storage_config, paths, None)
        _write(
            graph_progress / f"{graph.graph_name}.json",
            b'{"sessions":{"session":{"markers":{"conversation":[1,0]}}},"postgres_sessions":{}}',
        )
        _write(retired, retired_progress)
    initial = check_storage_format(paths)
    blockers = await _prepare_postgres_storage(paths, postgres_storage_config)
    assert blockers == ()
    volumes = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
    assert len(volumes) == 2
    assert all(volume.status == "current" and volume.stamp_path.is_file() for volume in volumes)
    if retained_ledger:
        assert retired.read_bytes() == retired_progress


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("legacy_input", "blocker"),
    [
        ("sqlite", "conversation_storage:"),
        ("split_sqlite", "conversation_storage:"),
        ("normalized_sqlite", "conversation_storage:"),
        ("auto_flush_queue", "auto_flush:"),
        ("auto_flush_progress", "auto_flush:"),
        ("graph_progress", "knowledge_graph:"),
    ],
)
async def test_postgres_startup_withholds_stamp_for_unconverted_sqlite_storage(
    tmp_path: Path,
    postgres_storage_config: Config,
    legacy_input: str,
    blocker: str,
) -> None:
    """A PostgreSQL startup must not certify a retained SQLite ledger it has not converted."""
    root = tmp_path / "data"
    sessions = tmp_path / "sessions" if legacy_input == "split_sqlite" else None
    paths = _paths(root, sessions)
    if legacy_input in {"sqlite", "split_sqlite", "normalized_sqlite"}:
        agent = "code_" if legacy_input == "normalized_sqlite" else "code"
        state_root = (sessions or root) / "agents" / "code"
        legacy = state_root / "sessions" / f"{agent}.db"
        legacy.parent.mkdir(parents=True)
        if agent == "code_":
            postgres_storage_config.agents[agent] = AgentConfig(display_name="Normalized")
        fixture = Path(__file__).parent / "fixtures" / "legacy_agno3" / "storage" / "agent_code.sql"
        with closing(sqlite3.connect(legacy)) as db:
            db.executescript(fixture.read_text(encoding="utf-8").replace("code_sessions", f"{agent}_sessions"))
    elif legacy_input == "auto_flush_queue":
        legacy = _write(root / "memory_flush_state.json", b"{}")
    elif legacy_input == "auto_flush_progress":
        legacy = _write(
            root / "tracking" / "memory_auto_flush.json",
            b'{"scopes":{"agents/code":{"session":{"marker":[1,"run"]}}}}',
        )
    else:
        graph = graph_scope("code", postgres_storage_config, paths, None)
        legacy = _write(
            root / "knowledge_graph" / "ingestion" / f"{graph.graph_name}.json",
            b'{"sessions":{"session":{"markers":{"conversation":[1,"run",0]}}}}',
        )
    before = legacy.read_bytes()
    initial = check_storage_format(paths)
    blockers = await _prepare_postgres_storage(paths, postgres_storage_config)
    volumes = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
    assert all(not volume.stamp_path.exists() for volume in volumes)
    assert any(reason.startswith(blocker) and legacy.name in reason for reason in blockers)
    if legacy.is_relative_to(root / "agents"):
        legacy = root / "agent_state" / legacy.relative_to(root)
    assert legacy.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "permission_error",
    [
        pytest.param("chmod", marks=pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")),
        "simulated",
    ],
)
async def test_startup_ignores_noise_in_knowledge_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    permission_error: str,
) -> None:
    """Skip OS entries and the private container, but still migrate a private knowledge base."""
    paths = _paths(tmp_path / "data")
    knowledge = paths.storage_root / "knowledge_db"
    private = knowledge / "private"
    private_bases = private / "namespace" / "knowledge_db"
    noise = [parent / "lost+found" for parent in (knowledge, private, private_bases)]
    for directory in noise:
        directory.mkdir(parents=True)
    settings = b'{"reason": "filesystem_watch"}'
    container_settings = _write(private / "indexing_settings.json", settings)
    base_settings = _write(private_bases / "docs" / "indexing_settings.json", settings)

    if permission_error == "simulated":
        real_stat = type(knowledge).stat

        def deny_traversal(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            # The directory itself can be stat'ed; inspecting anything inside it fails.
            if any(directory in path.parents for directory in noise):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return real_stat(path, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(type(knowledge), "stat", deny_traversal)
    else:
        for directory in noise:
            directory.chmod(0o000)

    try:
        with capture_logs() as logs:
            blockers = await prepare_runtime_storage(paths)
            (volume,) = finalize_storage_format(paths, blockers=blockers)
    finally:
        if permission_error == "chmod":
            for directory in noise:
                directory.chmod(0o700)

    stamp_events = [entry["event"] for entry in logs if entry["event"].startswith("storage_format_stamp")]
    assert (blockers, stamp_events, volume.stamp_path.exists()) == ((), ["storage_format_stamped"], True)
    assert json.loads(volume.stamp_path.read_bytes())["format_version"] == CURRENT_STORAGE_FORMAT_VERSION
    assert container_settings.read_bytes() == settings
    assert not (private / "refresh_status.json").exists()
    assert not base_settings.exists()
    assert json.loads(base_settings.with_name("refresh_status.json").read_bytes())["reason"] == "filesystem_watch"


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("layout", ["shared", "primary-private", "session-private"])
async def test_startup_ignores_noise_in_state_scanners(tmp_path: Path, layout: str) -> None:
    """OS entries must not prevent the scanners from completing or the volumes from converging."""
    root, sessions = tmp_path / "data", tmp_path / "sessions"
    paths = _paths(root, sessions if layout == "session-private" else None)
    if layout == "shared":
        namespaces = [root / name for name in ("agents", "teams", "workers")]
    else:
        namespaces = [(sessions if layout == "session-private" else root) / "private_instances"]
    noise = [namespace / "lost+found" for namespace in namespaces]
    for directory in noise:
        directory.mkdir(parents=True)
        _write(directory.with_name(".DS_Store"), b"OS metadata")
        directory.chmod(0o000)

    try:
        with capture_logs() as logs:
            pre = await prepare_runtime_storage(paths)
            post = await prepare_configured_storage(paths, Config())
            volumes = finalize_storage_format(paths, blockers=(*pre, *post))
    finally:
        for directory in noise:
            directory.chmod(0o700)

    stamp_events = [entry["event"] for entry in logs if entry["event"].startswith("storage_format_stamp")]
    stamps = [volume.stamp_path.exists() for volume in volumes]
    assert (pre, post, stamp_events, stamps) == (
        (),
        (),
        ["storage_format_stamped"] * len(volumes),
        [True] * len(volumes),
    )
    assert not [entry for entry in logs if entry["event"].startswith("Leaving an invalid private storage entry")]
    assert {volume.root for volume in volumes} == ({root, sessions} if layout == "session-private" else {root})
    assert all(
        json.loads(volume.stamp_path.read_bytes())["format_version"] == CURRENT_STORAGE_FORMAT_VERSION
        for volume in volumes
    )
    for receipt in (
        "tracking/private_storage_migrated.json",
        "tracking/state_root_records_moved.json",
        "tracking/team_memory_merged.json",
        "credentials/.primary-tool-settings-removed-from-workers.json",
    ):
        assert json.loads((root / receipt).read_bytes())["version"] == 1
    for directory in noise:
        assert directory.is_dir()
        assert directory.with_name(".DS_Store").read_bytes() == b"OS metadata"


@pytest.mark.asyncio
@pytest.mark.usefixtures("library_logging")
async def test_startup_does_not_read_worker_metadata_inside_os_noise(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Even a readable OS directory must not be considered a Docker worker."""
    paths = _paths(tmp_path / "data")
    metadata = _write(paths.storage_root / "workers" / ".Spotlight-V100" / "metadata" / "worker.json", b"not JSON")

    assert not await prepare_runtime_storage(paths)

    assert not [record for record in caplog.records if record.name.endswith(".legacy_docker_worker_metadata")]
    assert metadata.read_bytes() == b"not JSON"


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize(
    ("filename", "permissions", "blocker"),
    [
        ("external_triggers/replay.json", 0o500, "external_trigger_replay: delivery replay store is unavailable"),
        ("external_triggers/replay.json", 0, "external_trigger_replay: delivery replay store is unavailable"),
        ("slack/watches.json", 0, "slack_watches: could not import watches.json (PermissionError)"),
    ],
)
async def test_inaccessible_separate_control_state_withholds_the_stamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    permissions: int,
    blocker: str,
) -> None:
    """An inaccessible legacy input must not look absent even on Python 3.14."""
    control = tmp_path / "control"
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"MINDROOM_CONTROL_STATE_PATH": str(control)},
    )
    payload = b'{"nonces": {}, "events": {}, "watches": {}}\n'
    legacy = _write(control / filename, payload)
    initial = check_storage_format(paths)
    assert initial[0].status == "fresh"

    is_file = type(legacy).is_file

    def suppress_permission_errors(path: Path, *, follow_symlinks: bool = True) -> bool:
        # Match Python 3.14 on 3.13, too; the migration must use the error-preserving lstat probe.
        try:
            return is_file(path, follow_symlinks=follow_symlinks)
        except PermissionError:
            return False

    monkeypatch.setattr(type(legacy), "is_file", suppress_permission_errors)
    legacy.parent.chmod(permissions)
    try:
        pre = await prepare_runtime_storage(paths)
        post = await prepare_configured_storage(paths, Config())
    finally:
        legacy.parent.chmod(0o700)
    assert (*pre, *post) == (blocker,)
    with capture_logs() as logs:
        finalize_storage_format(paths, blockers=(*pre, *post), initial_statuses=initial)
    assert [entry["event"] for entry in logs] == ["storage_format_stamp_withheld"]
    assert legacy.read_bytes() == payload
    assert not initial[0].stamp_path.exists()


def test_doctor_created_roster_lock_does_not_trip_the_raised_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legacy access check creates a roster lock but leaves storage fresh for the next boot."""
    root = tmp_path / "data"
    config = _write(
        root / "config.yaml",
        b"memory:\n  backend: none\nmodels:\n  default:\n    provider: openai\n    id: test-model\n"
        b"agents:\n  demo:\n    display_name: Demo\n"
        b"authorization:\n  global_users: ['@reader:example.org']\n",
    )
    _set_floor(monkeypatch)
    monkeypatch.setattr(httpx, "get", Mock(return_value=httpx.Response(200, json={"versions": ["v1.11"]})))
    result = CliRunner().invoke(app, ["doctor", "--config", str(config), "--storage-path", str(root)])
    assert result.exit_code == 0, result.output
    assert (root / "tracking" / "personal_agents.lock").is_file()
    paths = resolve_runtime_paths(config_path=config, storage_path=root, process_env={})
    assert check_storage_format(paths)[0].status == "fresh"
