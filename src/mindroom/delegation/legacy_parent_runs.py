"""Bind pre-upgrade subagent waits to their parents using only primary-owned records."""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation.sessions import subagent_owner
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild, child_execution_identity
from mindroom.durable_write import write_json_file_durable
from mindroom.file_locks import advisory_file_lock
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.store import EventJournalStore

__all__ = ["backfill_legacy_subagent_parent_runs"]

logger = get_logger(__name__)
_RECEIPT = "subagent_parent_runs_backfilled.json"
_VERSION = {"version": 1}
_PAGE_SIZE = 100


@dataclass(frozen=True)
class _Session:
    path: Path
    payload: dict[str, object]
    child: DelegationChild
    child_owner: dict[str, object]


def _read_json_object(path: Path) -> dict[str, object]:
    if not stat.S_ISREG(path.lstat().st_mode):
        msg = "Expected a regular file"
        raise ValueError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        msg = "Expected a JSON object"
        raise TypeError(msg)
    return payload


def _receipt_current(receipt: Path) -> bool:
    try:
        return _read_json_object(receipt) == _VERSION
    except (OSError, TypeError, ValueError, RecursionError):
        return False


def _read_session(path: Path) -> _Session:
    payload = _read_json_object(path)
    if not isinstance(snapshot := payload.get("child"), dict):
        msg = "Expected a subagent child snapshot"
        raise TypeError(msg)
    child = DelegationChild.from_dict(snapshot)
    if child.subagent_id != path.stem or not isinstance(child.delegation_id, str) or not child.delegation_id:
        msg = "Invalid subagent or delegation ID"
        raise ValueError(msg)
    return _Session(path, payload, child, subagent_owner(child_execution_identity(child)))


def _scan_sessions(root: Path) -> tuple[dict[str, _Session], bool]:
    try:
        try:
            mode = root.lstat().st_mode
        except FileNotFoundError:
            return {}, True
        if not stat.S_ISDIR(mode):
            logger.warning("subagent_parent_run_backfill_unusable_directory", path=str(root))
            return {}, False
        paths = [path for path in root.iterdir() if path.suffix == ".json"]
    except OSError as error:
        logger.warning("subagent_parent_run_backfill_skipped", path=str(root), error=str(error))
        return {}, False

    sessions: dict[str, _Session] = {}
    duplicates: set[str] = set()
    clean = True
    for path in paths:
        try:
            entry = _read_session(path)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            logger.warning("subagent_parent_run_backfill_skipped", path=str(path), error=str(error))
            clean = False
            continue
        delegation_id = entry.child.delegation_id
        if delegation_id in sessions:
            logger.warning("subagent_parent_run_backfill_duplicate", path=str(path))
            duplicates.add(delegation_id)
        sessions[delegation_id] = entry
    for delegation_id in duplicates:
        del sessions[delegation_id]
    return sessions, clean and not duplicates


def _claims(
    continuation: ApprovalContinuation,
    sessions: Mapping[str, _Session],
) -> Iterator[tuple[_Session, str]]:
    identity = continuation.execution_identity
    root_owners = (
        tuple(
            subagent_owner(replace(identity, agent_name=name))
            for name in (continuation.entity_name, *continuation.team_member_names)
        )
        if continuation.entity_kind == "team"
        else (subagent_owner(identity),)
    )
    # Earlier cards can describe descendants of an attempt the current handle has already left behind.
    for call in continuation.calls:
        parent_run_id, owners = continuation.run_id, root_owners
        for delegation_id in call.tool_call_id.split(":")[:-1]:
            entry = sessions.get(delegation_id)
            if (
                entry is None
                or entry.payload.get("owner") not in owners
                or not entry.child.parent_requirement_id
                or entry.child.status in TERMINAL_CHILD_STATUSES
            ):
                break
            if "parent_run_id" not in entry.payload:
                yield entry, parent_run_id
            elif entry.payload["parent_run_id"] != parent_run_id:
                # A binding already made by the primary cannot authorize a different parent's path.
                break
            parent_run_id, owners = entry.child.run_id, (entry.child_owner,)
            if not parent_run_id:
                break


def _write_backfill(entry: _Session, parent_run_id: str) -> None:
    path = entry.path
    lock_path = path.with_suffix(".lock")
    if lock_path.is_symlink():
        msg = "Subagent storage must not use symlinks"
        raise ValueError(msg)
    with advisory_file_lock(lock_path):
        payload = _read_json_object(path)
        if "parent_run_id" in payload:
            return
        if payload != entry.payload:
            msg = "Subagent session changed during its backfill"
            raise ValueError(msg)
        write_json_file_durable(path, {**payload, "parent_run_id": parent_run_id}, strict_atomic_replace=True)


def _write_backfills(
    backfills: Mapping[Path, tuple[_Session, str]],
    receipt: Path,
    clean: bool,
) -> None:
    for path, (entry, parent_run_id) in backfills.items():
        try:
            _write_backfill(entry, parent_run_id)
        except (OSError, ValueError, TypeError, RecursionError) as error:
            logger.warning("subagent_parent_run_backfill_skipped", path=str(path), error=str(error))
            clean = False
    if clean:
        try:
            write_json_file_durable(receipt, _VERSION, strict_atomic_replace=True)
        except OSError as error:
            logger.warning("subagent_parent_run_backfill_skipped", path=str(receipt), error=str(error))


async def backfill_legacy_subagent_parent_runs(store: EventJournalStore, runtime_paths: RuntimePaths) -> None:
    """Recover legacy inline waits from journal cards while startup holds the journal and no bots run."""
    receipt = tracking_dir(runtime_paths) / _RECEIPT
    if await run_blocking_until_complete(_receipt_current, receipt):
        return
    sessions, clean = await run_blocking_until_complete(_scan_sessions, subagent_sessions_dir(runtime_paths))
    backfills: dict[Path, tuple[_Session, str]] = {}
    if any("parent_run_id" not in entry.payload for entry in sessions.values()):
        conflicts: set[Path] = set()
        cursor: str | None = None
        while page := await store.approval_continuations(limit=_PAGE_SIZE, after=cursor):
            for _, continuation in page:
                for entry, parent_run_id in _claims(continuation, sessions):
                    if entry.path in conflicts:
                        continue
                    if entry.path in backfills and backfills[entry.path][1] != parent_run_id:
                        logger.warning("subagent_parent_run_backfill_conflict", path=str(entry.path))
                        del backfills[entry.path]
                        conflicts.add(entry.path)
                    else:
                        backfills[entry.path] = (entry, parent_run_id)
            if len(page) < _PAGE_SIZE:
                break
            cursor = page[-1][1].approval_id
        clean = clean and not conflicts
    await run_blocking_until_complete(_write_backfills, backfills, receipt, clean)
