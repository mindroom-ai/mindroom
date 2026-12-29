"""Historical requester keys and verified private-storage aliases."""

# LEGACY_COMPAT: Relocated private directories without historical sibling aliases.
# Legacy format: relocated current private directories without historical sibling aliases.
# Last legacy release: v2026.9.36; verified historical aliases introduced in v2026.9.37.
# Handling: accept only aliases proven by the current owner and exact historical reconstruction.
# Real historical directories grant no alias access, including preserved recordless scopes.
# Usage discovery skips verified primary aliases and exact session mirrors; canonical
# directories remain scanned, and unverified aliases retain coverage warnings.
# Coverage: tests/test_private_storage_migration.py::test_completed_aliases_reject_tampering.
# Coverage: tests/test_private_storage_migration.py::test_worker_mount_plan_never_infers_historical_access.
# Coverage: tests/test_usage_stats_private.py::test_private_coverage_does_not_count_verified_alias_as_missing.

from __future__ import annotations

import os
import re
import stat
from typing import TYPE_CHECKING, NoReturn

from mindroom.path_confinement import open_directory_within_root
from mindroom.private_storage.private_instance_identity_store import (
    PrivateInstanceIdentityError,
    load_private_instance_identity,
    reconstruct_private_instance_worker_key,
)
from mindroom.tool_system.worker_routing import (
    normalize_worker_key_part,
    private_instance_scope_root_path,
    shared_storage_root,
)

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "historical_private_instance_worker_key",
    "is_verified_private_instance_alias",
    "load_private_instance_legacy_alias",
]


def historical_private_instance_worker_key(worker_key: str, requester_id: str) -> str:
    """Reconstruct the historical key after validating the exact private scope shape."""
    current = reconstruct_private_instance_worker_key(worker_key, requester_id)
    parts = current.split(":")
    requester = re.sub(r"[^a-zA-Z0-9._:@+-]+", "_", requester_id.strip()).strip("_") or "default"
    historical = f"v1:{normalize_worker_key_part(parts[1])}:{parts[2]}:{requester}"
    if parts[2] == "user_agent":
        historical += ":" + normalize_worker_key_part(parts[-1])
    if worker_key not in {historical, current}:
        _raise_invalid_record("does not match the historical or current requester encoding")
    return historical


def load_private_instance_legacy_alias(base_storage_path: Path, worker_key: str) -> Path | None:
    """Return the verified historical alias owned by this current canonical scope.

    The primary's protected namespace retains migration provenance. Owner records
    alone never authorize aliases, and a historical collision grants no access to
    the other current owner. Invalid records or namespace entries fail closed.
    """
    base = shared_storage_root(base_storage_path)
    canonical = private_instance_scope_root_path(base, worker_key)
    owner = load_private_instance_identity(base, canonical)
    if owner is None:
        if canonical.exists():
            _raise_invalid_record("has no canonical owner for its legacy alias")
        return None
    if owner.worker_key != worker_key:
        _raise_invalid_record("does not match the requested current key")
    historical = historical_private_instance_worker_key(worker_key, owner.requester_id)
    alias = private_instance_scope_root_path(base, historical)
    try:
        info = alias.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISDIR(info.st_mode):
        return None  # An unmigrated directory grants no additional mount access.
    if not stat.S_ISLNK(info.st_mode):
        _raise_invalid_record("legacy alias must be a symlink")
    # Read the literal target: Path normalization would accept './name' as 'name'.
    target_name = os.readlink(alias)  # noqa: PTH115 - Preserve the literal target text.
    if target_name in {"", ".", ".."} or "/" in target_name:
        _raise_invalid_record("legacy alias must name its canonical sibling")
    target = alias.parent / target_name
    _require_real_scope(base, target)
    target_owner = load_private_instance_identity(base, target)
    if target_owner is None:
        _raise_invalid_record("legacy alias has no current target owner")
    target_historical = historical_private_instance_worker_key(target_owner.worker_key, target_owner.requester_id)
    if private_instance_scope_root_path(base, target_historical) != alias:
        _raise_invalid_record("legacy alias does not match its current target owner")
    return alias if target == canonical else None


def _require_real_scope(base: Path, target: Path) -> None:
    try:
        with open_directory_within_root(base, target.relative_to(base)):
            pass
    except OSError:
        _raise_invalid_record("legacy alias target must be a real scope directory")


def _raise_invalid_record(reason: str) -> NoReturn:
    msg = f"Private instance identity record {reason}"
    raise PrivateInstanceIdentityError(msg)


def is_verified_private_instance_alias(base_storage_path: Path, alias: Path) -> bool:
    """Recognize a historical primary or session mirror without following its data.

    A session mirror must name the same canonical sibling as the protected,
    owner-verified primary alias. Other symlinks remain untrusted.
    """
    base = shared_storage_root(base_storage_path)
    try:
        target_name = os.readlink(alias)  # noqa: PTH115 - Verify the exact stored sibling name.
        if target_name in {"", ".", ".."} or "/" in target_name:
            return False
        target = alias.parent / target_name
        if target.is_symlink() or not target.is_dir():
            return False
        owner = load_private_instance_identity(base, base / "private_instances" / target_name)
        if owner is None:
            return False
        primary_alias = load_private_instance_legacy_alias(base, owner.worker_key)
        return (
            primary_alias is not None and primary_alias.name == alias.name and os.readlink(primary_alias) == target_name  # noqa: PTH115 - Compare the literal mirror target.
        )
    except (OSError, PrivateInstanceIdentityError):
        return False
