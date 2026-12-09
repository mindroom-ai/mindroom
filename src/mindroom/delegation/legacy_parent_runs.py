"""Bind legacy subagent waits using primary-owned records and settle the ones we cannot bind."""

from __future__ import annotations

import json
import stat
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import interrupt_child
from mindroom.delegation.sessions import continuation_owners, subagent_owner, update_subagent_turn
from mindroom.delegation.state import (
    RESTART_INTERRUPTION_REASON,
    TERMINAL_CHILD_STATUSES,
    DelegationChild,
    child_execution_identity,
)
from mindroom.delegation.storage import delegation_storage_config
from mindroom.durable_write import write_json_file_durable
from mindroom.file_locks import advisory_file_lock
from mindroom.logging_config import get_logger
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload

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


type _RootOwners = dict[str, list[tuple[dict[str, object], str]]]
type _MemberAnchors = dict[tuple[str, str], _Session]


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
    owner = parse_tool_execution_identity_payload(payload.get("owner"), error_prefix="Subagent owner")
    parent_run_id = payload.get("parent_run_id")
    if parent_run_id is not None and (not isinstance(parent_run_id, str) or not parent_run_id):
        msg = "Invalid subagent parent run ID"
        raise ValueError(msg)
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
    if child.parent_requirement_id and not owner.session_id:
        msg = "Subagent owner.session_id must be a non-empty string"
        raise ValueError(msg)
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
            if entry is None or entry.payload.get("owner") not in owners or not entry.child.parent_requirement_id:
                break
            if "parent_run_id" not in entry.payload:
                yield entry, parent_run_id
            elif entry.payload["parent_run_id"] != parent_run_id:
                # A binding already made by the primary cannot authorize a different parent's path.
                break
            if not entry.has_live_wait:
                break
            parent_run_id, owners = entry.child.run_id, (entry.child_owner,)
            if not parent_run_id:
                break


async def _journal_claims(
    store: EventJournalStore,
    sessions: Mapping[str, _Session],
    root_owners: _RootOwners,
    member_anchors: _MemberAnchors,
) -> AsyncIterator[tuple[_Session, str]]:
    cursor: str | None = None
    while page := await store.approval_continuations(limit=_PAGE_SIZE, after=cursor):
        for _, continuation in page:
            owners = tuple(subagent_owner(owner) for owner in continuation_owners(continuation))
            run_id = continuation.run_id
            root_owners.setdefault(run_id, []).append((owners[0], run_id))
            if continuation.entity_kind == "team" and (member_owners := owners[1:]):
                # Earlier cards can identify the member run through its root child, but not bind its descendants.
                for call in (*continuation.calls, *continuation.earlier_calls):
                    delegation_id, separator, _ = call.tool_call_id.partition(":")
                    if (
                        separator
                        and (entry := sessions.get(delegation_id)) is not None
                        and entry.payload.get("owner") in member_owners
                        and entry.child.record_locator
                        and ("parent_run_id" not in entry.payload or entry.payload["parent_run_id"] == run_id)
                    ):
                        member_anchors[delegation_id, run_id] = entry
            for claim in _claims(continuation, sessions, owners):
                yield claim
        if len(page) < _PAGE_SIZE:
            break
        cursor = page[-1][1].approval_id


def _read_primary_run(
    entry: _Session,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[dict[str, object] | None, bool]:
    child = entry.child
    if not child.record_locator:
        return None, True
    try:
        locator = DelegationRecordLocator.from_dict(child.record_locator)
        owner = DelegationRecordOwner(delegation_storage_config(config, child.storage_bindings), runtime_paths)
        run = owner.read_primary_run(locator)
    except FileNotFoundError:
        # Pre-record waits may still have a journal claim.
        return None, True
    except (TypeError, ValueError, KeyError, RuntimeError) as error:
        logger.warning("subagent_parent_run_backfill_audit_unreadable", path=str(entry.path), error=str(error))
        return None, False
    if (run.get("delegation_id"), run.get("subagent_id")) != (child.delegation_id, child.subagent_id):
        return None, True
    return run, True


def _audit_claims(
    sessions: Mapping[str, _Session],
    root_owners: _RootOwners,
    member_anchors: _MemberAnchors,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[list[tuple[_Session, str]], bool]:
    claims: list[tuple[_Session, str]] = []
    clean = True
    for (_, team_run_id), anchor in member_anchors.items():
        run, readable = _read_primary_run(anchor, config, runtime_paths)
        clean = clean and readable
        if run is None or run.get("parent_delegation_id") is not None:
            continue
        member_run_id = run.get("parent_run_id")
        if isinstance(member_run_id, str) and member_run_id and member_run_id != team_run_id:
            # The journal scan matched this owner against the continuation's frozen member owners.
            member_owner = cast("dict[str, object]", anchor.payload["owner"])
            root_owners.setdefault(member_run_id, []).append((member_owner, team_run_id))
    for entry in sessions.values():
        if "parent_run_id" in entry.payload or not entry.has_live_wait:
            continue
        run, readable = _read_primary_run(entry, config, runtime_paths)
        clean = clean and readable
        if run is None:
            continue
        parent_id, parent_run_id = run.get("parent_delegation_id"), run.get("parent_run_id")
        if not isinstance(parent_run_id, str) or not parent_run_id:
            continue
        session_owner = entry.payload.get("owner")
        if parent_id is None:
            claims.extend(
                (entry, binding_run_id)
                for owner, binding_run_id in root_owners.get(parent_run_id, ())
                if session_owner == owner
            )
        elif (
            isinstance(parent_id, str)
            and (parent := sessions.get(parent_id)) is not None
            and parent.child.run_id == parent_run_id
            and parent.child.status not in TERMINAL_CHILD_STATUSES
            and session_owner == parent.child_owner
        ):
            claims.append((entry, parent_run_id))
    return claims, clean


async def _find_backfills(
    store: EventJournalStore,
    sessions: Mapping[str, _Session],
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[dict[str, str], bool]:
    if not any("parent_run_id" not in entry.payload for entry in sessions.values()):
        return {}, True
    candidates: dict[str, str | None] = {}
    clean = True

    def claim(entry: _Session, parent_run_id: str) -> None:
        nonlocal clean
        delegation_id = entry.child.delegation_id
        if delegation_id not in candidates:
            candidates[delegation_id] = parent_run_id
        elif (existing := candidates[delegation_id]) is not None and existing != parent_run_id:
            logger.warning("subagent_parent_run_backfill_conflict", path=str(entry.path))
            candidates[delegation_id] = None
            clean = False

    root_owners: _RootOwners = {}
    member_anchors: _MemberAnchors = {}
    async for entry, parent_run_id in _journal_claims(store, sessions, root_owners, member_anchors):
        claim(entry, parent_run_id)
    audit_claims, audit_clean = await run_blocking_until_complete(
        _audit_claims,
        sessions,
        root_owners,
        member_anchors,
        config,
        runtime_paths,
    )
    for entry, parent_run_id in audit_claims:
        claim(entry, parent_run_id)
    return {key: run_id for key, run_id in candidates.items() if run_id is not None}, clean and audit_clean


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


def _write_backfills(backfills: Iterable[tuple[_Session, str]]) -> None:
    for entry, parent_run_id in backfills:
        _write_backfill(entry, parent_run_id)


def _orphan_tree(
    sessions: Mapping[str, _Session],
    backfills: Mapping[str, str],
) -> tuple[list[Path], dict[Path, list[Path]]]:
    parents_by_run: dict[str, list[_Session]] = defaultdict(list)
    for entry in sessions.values():
        if isinstance(run_id := entry.child.run_id, str) and run_id:
            parents_by_run[run_id].append(entry)

    roots: list[Path] = []
    descendants: dict[Path, list[Path]] = defaultdict(list)
    for delegation_id, entry in sessions.items():
        if not entry.has_live_wait:
            continue
        parent_run_id = backfills.get(delegation_id, entry.payload.get("parent_run_id"))
        if isinstance(parent_run_id, str) and parent_run_id:
            for parent in parents_by_run.get(parent_run_id, ()):
                if entry.payload.get("owner") != parent.child_owner:
                    continue
                descendants[parent.path].append(entry.path)
                if parent.child.status in TERMINAL_CHILD_STATUSES:
                    # A previous boot may have settled the parent before reaching this bound wait.
                    roots.append(entry.path)
        elif "parent_run_id" not in entry.payload:
            roots.append(entry.path)
    return roots, descendants


async def _settle_orphans(
    pending: list[Path],
    descendants: Mapping[Path, list[Path]],
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    clean = True
    visited: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        try:
            # A runner cascade may already have settled this handle; its on-disk outcome stands.
            child = (await run_blocking_until_complete(_read_session, path)).child
            if child.status not in TERMINAL_CHILD_STATUSES:
                if child.child_agent_name in config.agents or child.child_agent_name in child.storage_bindings:
                    await interrupt_child(
                        child,
                        config=config,
                        runtime_paths=runtime_paths,
                        reason=RESTART_INTERRUPTION_REASON,
                        status="failed",
                    )
                else:
                    child.status, child.result = "failed", RESTART_INTERRUPTION_REASON
                    await update_subagent_turn(child, runtime_paths)
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            logger.warning("subagent_parent_run_backfill_orphan_unsettled", path=str(path), error=str(error))
            clean = False
            continue
        # Even a terminal parent can have an abandoned wait its runner row did not visit.
        pending.extend(descendants.get(path, ()))
    return clean


def _write_receipt(receipt: Path) -> bool:
    try:
        write_json_file_durable(receipt, _VERSION, strict_atomic_replace=True)
    except OSError as error:
        logger.warning("subagent_parent_run_backfill_skipped", path=str(receipt), error=str(error))
        return False
    return True


# LEGACY_COMPAT: Legacy inline subagent turns without a parent run binding.
# Legacy format: `subagent_sessions/<id>.json` stores the owner and child, but no top-level `parent_run_id`.
# Last legacy release: v2026.12.307; the replacement writes `parent_run_id` at reservation (null for unbound turns).
# Handling: Before approval signals or job recovery, bind waits proven by current reply approval cards, including
# terminal outcomes still named by a card, without descending past a terminal child. For live waits also accept
# primary audit snapshots corroborated by a journaled root owner, member run proven by a journaled card and its
# root child's audit, or live parent handle. Never use workspace exports or parent conversation DBs as evidence.
# After job runtime initialization and plugin lifespan startup, settle unclaimed waits and their proven descendants
# on a clean scan, including waits whose parent was settled on a prior boot. Read only their own child runs as needed.
# A written receipt allows the storage-format stamp on the same boot if no other migration is blocked.
# Malformed or conflicting records and unreadable child conversation storage withhold the receipt without aborting startup.
# Primary-owned session file read or write errors abort startup for retry.
# Missing session directories and pre-record waits are not errors.
# Coverage: tests/test_delegation_legacy_parent_runs.py::test_startup_backfills_only_legacy_waits_named_by_the_journal,
# tests/test_delegation_legacy_parent_runs.py::test_startup_binds_a_terminal_child_named_by_a_journal_card,
# tests/test_delegation_legacy_parent_runs.py::test_startup_binds_a_sibling_paused_before_the_journal_advanced,
# tests/test_delegation_legacy_parent_runs.py::test_startup_settles_another_members_child_paused_before_the_journal_advanced,
# tests/test_delegation_legacy_parent_runs.py::test_a_legacy_pause_without_a_record_does_not_block_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_startup_settles_proven_descendants_without_the_parents_runner_state,
# tests/test_delegation_legacy_parent_runs.py::test_malformed_orphan_runner_metadata_withholds_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_startup_settles_orphans_after_plugin_lifespans_start,
# tests/test_delegation_legacy_parent_runs.py::test_storage_format_stamp_waits_for_legacy_orphan_settlement,
# tests/test_delegation_legacy_parent_runs.py::test_an_empty_install_records_the_receipt_without_reading_approvals,
# tests/test_delegation_legacy_parent_runs.py::test_startup_orphan_settlement_error_withholds_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_a_legacy_pause_with_unhashable_status_withholds_the_receipt,
# tests/test_delegation_legacy_parent_runs.py::test_failed_binding_write_aborts_startup_with_ready_approval_intact,
# tests/test_delegation_legacy_parent_runs.py::test_invalid_legacy_handle_withholds_the_receipt_and_stamp,
# tests/test_delegation_legacy_parent_runs.py::test_failed_backfill_receipt_write_withholds_the_stamp,
# tests/test_background_subagent_behavior.py::test_recovery_settles_a_legacy_nested_job_wait.
async def backfill_legacy_subagent_parent_runs(
    store: EventJournalStore,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    blockers: list[str] | None = None,
    settle_orphans: bool = True,
) -> bool:
    """Bind legacy inline waits before approvals load; return whether orphan settlement is deferred until plugins start."""
    receipt = tracking_dir(runtime_paths) / _RECEIPT
    if await run_blocking_until_complete(_receipt_current, receipt):
        return False
    sessions, sessions_clean = await run_blocking_until_complete(_scan_sessions, subagent_sessions_dir(runtime_paths))
    backfills, claims_clean = await _find_backfills(store, sessions, config, runtime_paths)
    # Bind any proven descendants first, so interrupting their orphaned parent can cancel them too.
    await run_blocking_until_complete(
        _write_backfills,
        ((sessions[key], run_id) for key, run_id in backfills.items()),
    )
    if sessions_clean and claims_clean:
        orphans, descendants = _orphan_tree(sessions, backfills)
        if orphans and not settle_orphans:
            if blockers is not None:
                blockers.append("subagent_parent_runs: orphan settlement pending until plugins start")
            return True
        if not orphans or await _settle_orphans(orphans, descendants, config, runtime_paths):
            if not await run_blocking_until_complete(_write_receipt, receipt) and blockers is not None:
                blockers.append("subagent_parent_runs: could not write backfill receipt")
            return False
    if blockers is not None:
        blockers.append("subagent_parent_runs: could not verify every legacy binding")
    return False
