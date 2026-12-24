"""Add missing fields to child snapshots in subagent session files before any bot starts."""

from __future__ import annotations

import json
import stat
from typing import TYPE_CHECKING, Any, cast

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation.state import DelegationChild
from mindroom.durable_write import write_json_file_durable
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

_RECEIPT = "subagent_snapshots_migrated.json"
_RECEIPT_VERSION = 1


# LEGACY_COMPAT: Delegation child snapshots stored without a field a later release added.
# Legacy format: A child snapshot in `subagent_sessions/<id>.json` with missing `agent_mode`, `persona`, or
# `requested_model_name`, a null `requested_model_name`, or a persona missing `skills` or `knowledge`.
# Last legacy release: v2026.10.18 without `agent_mode`, v2026.10.230 without `persona`, v2026.10.244 without
# `requested_model_name`, v2026.10.245 without a persona's `skills`, and v2026.10.263 without its `knowledge`; the
# release after each writes the field. Through v2026.10.693, a child read without a requested model was written back
# with a null one. Background job adapters hold no such snapshot: the job store current code reads, the event journal's
# `tool_jobs` table, first shipped in v2026.10.289, and each adapter there holds a child that release or a later one
# prepared, with every field and its requested model; the jobs of v2026.9.165, reverted in v2026.9.166, lived in
# `tool_jobs/` files nothing reads.
# Handling: `migrate_subagent_sessions` fills the original defaults before bots start: standard mode, no persona,
# the recorded model as the requested one, no skills, and null knowledge (derive it from the persona's tools).
# Unreadable files and snapshots the current reader still rejects are logged and left unchanged. A clean scan writes
# `tracking/subagent_snapshots_migrated.json`; an unreadable directory, symlink, unreadable file, or rejected child
# withholds that receipt so the next start retries. Bump `_RECEIPT_VERSION` when the snapshot shape changes. Delete
# the receipt if restoring older `subagent_sessions/` files without restoring `tracking/`.
# Coverage: tests/test_legacy_delegation_snapshots.py::test_a_second_start_changes_nothing
# tests/test_legacy_delegation_snapshots.py::test_a_session_file_the_reader_rejects_stays_as_stored
# tests/test_legacy_delegation_snapshots.py::test_an_unreadable_session_file_neither_stops_startup_nor_changes
# tests/test_delegation_minimal_mode.py::test_child_snapshot_without_mode_continues_in_standard_mode.
def _normalize_child(child: object) -> tuple[object, bool]:
    """Return ``(normalized_child, clean)`` for a stored child snapshot.

    The returned child is ``child`` itself when it needs no rewrite or when the current reader rejects it even with
    every legacy field filled. ``clean`` is ``False`` whenever ``child`` is not a dict or is rejected by
    ``DelegationChild.from_dict``.
    """
    if not isinstance(child, dict):
        return child, False
    current: dict[str, Any] = {"agent_mode": "standard", "persona": None, **cast("dict[str, Any]", child)}
    if current.get("requested_model_name") is None:
        current["requested_model_name"] = current.get("model_name")
    if isinstance(persona := current["persona"], dict):
        current["persona"] = {"skills": [], "knowledge": None, **persona}
    try:
        DelegationChild.from_dict(current)
    except (ValueError, KeyError, TypeError):
        return child, False
    return (child if current == child else current), True


def _receipt_current(receipt: Path) -> bool:
    """Return whether ``receipt`` records that this migration version already completed cleanly."""
    if receipt.is_symlink() or not receipt.is_file():
        return False
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("version") == _RECEIPT_VERSION


async def migrate_subagent_sessions(runtime_paths: RuntimePaths, *, blockers: list[str] | None = None) -> None:
    """Rewrite each subagent session file whose child an earlier release stored, before any bot reads one."""
    await run_blocking_until_complete(_migrate_subagent_sessions, runtime_paths, blockers)


def _migrate_subagent_sessions(runtime_paths: RuntimePaths, blockers: list[str] | None) -> None:
    pending = [] if blockers is None else blockers
    receipt = tracking_dir(runtime_paths) / _RECEIPT
    if _receipt_current(receipt):
        return
    root = subagent_sessions_dir(runtime_paths)
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            pending.append(f"subagent_snapshots: unusable directory {root}")
            return
        entries = sorted(path for path in root.iterdir() if path.name.endswith(".json"))
    except FileNotFoundError:
        return
    except OSError as error:
        pending.append(f"subagent_snapshots: cannot list {root}")
        logger.warning("subagent_session_rewrite_skipped", path=str(root), error=str(error))
        return
    clean = True
    for path in entries:
        try:
            clean = _rewrite_session_snapshot(path) and clean
        except OSError as error:
            clean = False
            pending.append(f"subagent_snapshots: cannot rewrite {path}")
            logger.warning("subagent_session_rewrite_skipped", path=str(path), error=str(error))
    if clean:
        write_json_file_durable(receipt, {"version": _RECEIPT_VERSION}, strict_atomic_replace=True)


def _rewrite_session_snapshot(path: Path) -> bool:
    if not stat.S_ISREG(path.lstat().st_mode):
        return False
    try:
        payload = json.loads(path.read_text())
        stored = payload["child"]
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        # Its reader fails for this subagent alone, as before the rewrite, so the rest of startup goes on.
        logger.warning("subagent_session_rewrite_skipped", path=str(path), error=str(error))
        return False
    child, clean = _normalize_child(stored)
    if clean and child is not stored:
        # The replacement is atomic, so the next start resumes a partially completed rewrite.
        write_json_file_durable(path, {**payload, "child": child}, strict_atomic_replace=True)
    return clean


__all__ = [
    "migrate_subagent_sessions",
]
