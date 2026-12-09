"""Bind pre-upgrade subagent waits to their parents using only primary-owned records."""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.sessions import continuation_owners, subagent_owner
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild, child_execution_identity
from mindroom.delegation.storage import delegation_storage_config
from mindroom.durable_write import write_json_file_durable
from mindroom.file_locks import advisory_file_lock
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
    from pathlib import Path

    from mindroom.config.main import Config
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

    @property
    def has_live_wait(self) -> bool:
        return bool(self.child.parent_requirement_id) and self.child.status not in TERMINAL_CHILD_STATUSES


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
    if not isinstance(child.status, str) or not isinstance(child.parent_requirement_id, str):
        msg = "Invalid subagent status or parent requirement ID"
        raise TypeError(msg)
    return _Session(path, payload, child, subagent_owner(child_execution_identity(child)))


def _scan_sessions(root: Path) -> tuple[dict[str, _Session], bool]:
    try:
        mode = root.lstat().st_mode
    except FileNotFoundError:
        return {}, True
    if not stat.S_ISDIR(mode):
        logger.warning("subagent_parent_run_backfill_unusable_directory", path=str(root))
        return {}, False
    paths = [path for path in root.iterdir() if path.suffix == ".json"]

    sessions: dict[str, _Session | None] = {}
    clean = True
    for path in paths:
        try:
            entry = _read_session(path)
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            logger.warning("subagent_parent_run_backfill_skipped", path=str(path), error=str(error))
            clean = False
            continue
        delegation_id = entry.child.delegation_id
        if delegation_id in sessions:
            logger.warning("subagent_parent_run_backfill_duplicate", path=str(path))
            sessions[delegation_id] = None
            clean = False
        else:
            sessions[delegation_id] = entry
    return {key: entry for key, entry in sessions.items() if entry is not None}, clean


def _claims(
    continuation: ApprovalContinuation,
    sessions: Mapping[str, _Session],
    root_owners: tuple[dict[str, object], ...],
) -> Iterator[tuple[_Session, str]]:
    # Only the current generation's calls: earlier_calls can describe descendants of an attempt
    # the current handle has already left behind.
    for call in continuation.calls:
        parent_run_id, owners = continuation.run_id, root_owners
        for delegation_id in call.tool_call_id.split(":")[:-1]:
            entry = sessions.get(delegation_id)
            if entry is None or entry.payload.get("owner") not in owners or not entry.has_live_wait:
                break
            if "parent_run_id" not in entry.payload:
                yield entry, parent_run_id
            elif entry.payload["parent_run_id"] != parent_run_id:
                # A binding already made by the primary cannot authorize a different parent's path.
                break
            parent_run_id, owners = entry.child.run_id, (entry.child_owner,)
            if not parent_run_id:
                break


async def _journal_claims(
    store: EventJournalStore,
    sessions: Mapping[str, _Session],
    root_owners: dict[str, list[dict[str, object]]],
) -> AsyncIterator[tuple[_Session, str]]:
    cursor: str | None = None
    while page := await store.approval_continuations(limit=_PAGE_SIZE, after=cursor):
        for _, continuation in page:
            owners = tuple(subagent_owner(owner) for owner in continuation_owners(continuation))
            # A team member's audit names its member run, not the continuation's root run.
            root_owners.setdefault(continuation.run_id, []).append(owners[0])
            for claim in _claims(continuation, sessions, owners):
                yield claim
        if len(page) < _PAGE_SIZE:
            break
        cursor = page[-1][1].approval_id


def _audit_claims(
    sessions: Mapping[str, _Session],
    root_owners: Mapping[str, list[dict[str, object]]],
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[list[tuple[_Session, str]], bool]:
    claims: list[tuple[_Session, str]] = []
    clean = True
    for entry in sessions.values():
        child = entry.child
        if "parent_run_id" in entry.payload or not entry.has_live_wait or not child.record_locator:
            continue
        try:
            locator = DelegationRecordLocator.from_dict(child.record_locator)
            owner = DelegationRecordOwner(delegation_storage_config(config, child.storage_bindings), runtime_paths)
            run = owner.read_primary_run(locator)
        except FileNotFoundError:
            # Pre-record waits may still have a journal claim.
            continue
        except (TypeError, ValueError, KeyError, RuntimeError) as error:
            logger.warning("subagent_parent_run_backfill_audit_unreadable", path=str(entry.path), error=str(error))
            clean = False
            continue
        parent_id, parent_run_id = run.get("parent_delegation_id"), run.get("parent_run_id")
        if not (
            run.get("delegation_id") == child.delegation_id
            and run.get("subagent_id") == child.subagent_id
            and isinstance(parent_run_id, str)
            and parent_run_id
        ):
            continue
        session_owner = entry.payload.get("owner")
        if parent_id is None:
            if session_owner not in root_owners.get(parent_run_id, ()):
                continue
        elif not (
            isinstance(parent_id, str)
            and (parent := sessions.get(parent_id)) is not None
            and parent.child.run_id == parent_run_id
            and parent.child.status not in TERMINAL_CHILD_STATUSES
            and session_owner == parent.child_owner
        ):
            continue
        claims.append((entry, parent_run_id))
    return claims, clean


def _write_backfill(entry: _Session, parent_run_id: str) -> None:
    path = entry.path
    lock_path = path.with_suffix(".lock")
    if lock_path.is_symlink():
        msg = "Subagent storage must not use symlinks"
        raise ValueError(msg)
    with advisory_file_lock(lock_path):
        payload = _read_json_object(path)
        if payload.get("parent_run_id") == parent_run_id:
            return
        if payload != entry.payload:
            msg = "Subagent session changed during its backfill"
            raise ValueError(msg)
        write_json_file_durable(path, {**payload, "parent_run_id": parent_run_id}, strict_atomic_replace=True)


def _write_backfills(backfills: Iterable[tuple[_Session, str]], receipt: Path, clean: bool) -> None:
    for entry, parent_run_id in backfills:
        _write_backfill(entry, parent_run_id)
    if clean:
        try:
            write_json_file_durable(receipt, _VERSION, strict_atomic_replace=True)
        except OSError as error:
            logger.warning("subagent_parent_run_backfill_skipped", path=str(receipt), error=str(error))


# LEGACY_COMPAT: Legacy inline subagent turns without a parent run binding.
# Legacy format: `subagent_sessions/<id>.json` stores the owner and child, but no top-level `parent_run_id`.
# Last legacy release: v2026.12.307; the replacement writes `parent_run_id` at reservation (null for unbound turns).
# Handling: Before approval signals or job recovery, bind live waits proven by current reply approval cards or by
# primary audit snapshots corroborated by a journaled root owner or live parent handle. Never read workspace exports
# or conversation DBs.
# Malformed or conflicting records withhold the receipt; operational read errors or failed binding writes abort startup
# for retry. Missing session directories and pre-record waits are not errors.
# Coverage: tests/test_delegation_legacy_parent_runs.py::test_startup_backfills_only_legacy_waits_named_by_the_journal,
# tests/test_delegation_legacy_parent_runs.py::test_startup_binds_a_sibling_paused_before_the_journal_advanced,
# tests/test_delegation_legacy_parent_runs.py::test_a_legacy_pause_without_a_record_does_not_block_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_a_legacy_pause_with_unhashable_status_withholds_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_failed_binding_write_aborts_startup_with_ready_approval_intact,
# tests/test_background_subagent_behavior.py::test_recovery_settles_a_legacy_nested_job_wait.
async def backfill_legacy_subagent_parent_runs(
    store: EventJournalStore,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    blockers: list[str] | None = None,
) -> None:
    """Recover legacy inline waits while startup holds the journal and no bots run."""
    receipt = tracking_dir(runtime_paths) / _RECEIPT
    if await run_blocking_until_complete(_receipt_current, receipt):
        return
    sessions, clean = await run_blocking_until_complete(_scan_sessions, subagent_sessions_dir(runtime_paths))
    backfills: dict[Path, tuple[_Session, str] | None] = {}

    def claim(entry: _Session, parent_run_id: str) -> None:
        nonlocal clean
        path = entry.path
        if path not in backfills:
            backfills[path] = (entry, parent_run_id)
        elif (existing := backfills[path]) is not None and existing[1] != parent_run_id:
            logger.warning("subagent_parent_run_backfill_conflict", path=str(path))
            backfills[path] = None
            clean = False

    if any("parent_run_id" not in entry.payload for entry in sessions.values()):
        root_owners: dict[str, list[dict[str, object]]] = {}
        async for entry, parent_run_id in _journal_claims(store, sessions, root_owners):
            claim(entry, parent_run_id)
        audit_claims, audit_clean = await run_blocking_until_complete(
            _audit_claims,
            sessions,
            root_owners,
            config,
            runtime_paths,
        )
        for entry, parent_run_id in audit_claims:
            claim(entry, parent_run_id)
        clean = clean and audit_clean
    bindings = (binding for binding in backfills.values() if binding is not None)
    await run_blocking_until_complete(_write_backfills, bindings, receipt, clean)
    if blockers is not None and not clean:
        blockers.append("subagent_parent_runs: could not verify every legacy binding")
