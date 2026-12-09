"""Runtime-owned subagent handles, separate from editable workspace audit exports."""

from __future__ import annotations

import asyncio
import fcntl
import json
import re
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import subagent_sessions_dir
from mindroom.delegation.parent_updates import (
    PARENT_CHANNEL_KEY,
    ParentChannelState,
    parse_parent_channel,
    serialize_parent_channel,
)
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.durable_write import create_directory_durable, write_json_file_durable
from mindroom.file_locks import advisory_file_lock
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload, serialize_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Iterator
    from pathlib import Path
    from typing import Any

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "SUBAGENT_BUSY",
    "SUBAGENT_PREFIX_PATTERN",
    "PausedChildTools",
    "SubagentSessionError",
    "continuation_owners",
    "load_owned_subagent_turn",
    "load_paused_child_tools",
    "load_retained_subagent_turn",
    "load_subagent",
    "matches_subagent_owner",
    "reserve_subagent_turn",
    "resolve_subagent_id",
    "subagent_liveness",
    "subagent_owner",
    "subagent_recovery_lock",
    "update_subagent_turn",
    "update_subagent_turn_sync",
]

_UNAVAILABLE = "Subagent ID is not available in this conversation."
SUBAGENT_BUSY = "Subagent is busy or awaiting approval. Finish its current turn before sending a follow-up."
_SUBAGENT_ID_PATTERN = re.compile(r"[a-f0-9]{32}")
SUBAGENT_PREFIX_PATTERN = re.compile(r"[a-f0-9]{8,31}")
_LOOKUP_PATTERN = re.compile(r"[a-f0-9]{8}[a-f0-9-]{0,28}")


@dataclass(frozen=True)
class PausedChildTools:
    """Primary-owned attachment grants and handoffs for one exact paused child turn."""

    attachment_ids: tuple[str, ...] = ()
    parent_channel: ParentChannelState = field(default_factory=ParentChannelState)


class SubagentSessionError(ValueError):
    """A handle cannot be used by this caller or already owns another turn."""

    def __init__(self, message: str, *, unavailable: bool = True, hint: bool = False) -> None:
        super().__init__(message)
        self.unavailable = unavailable
        self.hint = hint


def _path(subagent_id: str, paths: RuntimePaths) -> Path:
    if not _SUBAGENT_ID_PATTERN.fullmatch(subagent_id):
        raise SubagentSessionError(_UNAVAILABLE)
    root = subagent_sessions_dir(paths)
    path = root / f"{subagent_id}.json"
    if (
        root.is_symlink()
        or path.is_symlink()
        or path.with_suffix(".lock").is_symlink()
        or path.with_suffix(".active.lock").is_symlink()
    ):
        msg = "Subagent storage must not use symlinks."
        raise SubagentSessionError(msg)
    return path


def subagent_owner(identity: ToolExecutionIdentity) -> dict[str, object]:
    """Serialize a caller in the canonical scope stored on its subagent handles."""
    # A root event and a later thread reply have different raw thread IDs.
    # Their canonical conversation, requester, and transport scope are identical.
    return serialize_tool_execution_identity(replace(identity, thread_id=identity.resolved_thread_id))


def continuation_owners(continuation: ApprovalContinuation) -> tuple[ToolExecutionIdentity, ...]:
    """Return the caller identities a reply continuation can own, including its frozen team members."""
    owner = continuation.execution_identity
    if continuation.entity_kind != "team":
        return (owner,)
    return tuple(
        replace(owner, agent_name=name)
        for name in dict.fromkeys((continuation.entity_name, *continuation.team_member_names))
    )


def matches_subagent_owner(payload: object, owner: ToolExecutionIdentity) -> bool:
    """Check a saved hook's identity against its caller's canonical ownership scope."""
    try:
        identity = parse_tool_execution_identity_payload(payload)
    except TypeError:
        return False
    return (
        bool(owner.session_id)
        and subagent_owner(identity) == subagent_owner(owner)
        # Hook delivery falls back to the raw thread if no resolved thread was available.
        and (identity.resolved_thread_id or identity.thread_id) == (owner.resolved_thread_id or owner.thread_id)
    )


def _read_owned_payload(path: Path, owner: ToolExecutionIdentity) -> dict[str, Any]:
    if not owner.session_id or not path.exists():
        raise SubagentSessionError(_UNAVAILABLE)
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or payload.get("owner") != subagent_owner(owner):
        raise SubagentSessionError(_UNAVAILABLE)
    return payload


def _read(path: Path, owner: ToolExecutionIdentity) -> DelegationChild:
    return DelegationChild.from_dict(_read_owned_payload(path, owner)["child"])


def _matches_scope(child: DelegationChild, subagent_id: str, owner: ToolExecutionIdentity, depth: int) -> bool:
    return child.subagent_id == subagent_id and child.caller_agent_name == owner.agent_name and child.depth == depth + 1


def _owned_prefix_matches(
    prefix: str,
    *,
    owner: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
    depth: int,
    exclude_workflow: bool,
) -> list[str]:
    root = subagent_sessions_dir(runtime_paths)
    if root.is_symlink():
        msg = "Subagent storage must not use symlinks."
        raise SubagentSessionError(msg)
    matches: list[str] = []
    for path in sorted(root.glob(f"{prefix}*.json")):
        candidate = path.stem
        with suppress(OSError, KeyError, TypeError, ValueError):
            child = _read(_path(candidate, runtime_paths), owner)
            if _matches_scope(child, candidate, owner, depth) and (
                not exclude_workflow or child.workflow_run_id is None
            ):
                matches.append(candidate)
    return matches


def _unavailable_error(prefix: str, owned: list[str]) -> SubagentSessionError:
    if len(owned) == 1:
        return SubagentSessionError(f'{_UNAVAILABLE} Did you mean "{owned[0]}"?', hint=True)
    if owned:
        msg = f'{_UNAVAILABLE} Subagents matching prefix "{prefix}": {", ".join(owned)}.'
        return SubagentSessionError(msg, hint=True)
    return SubagentSessionError(_UNAVAILABLE)


async def resolve_subagent_id(
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
    depth: int,
    exclude_workflow: bool = False,
) -> str:
    """Resolve full IDs or unique owned prefixes, suggesting owned handles with the same first eight hex digits."""
    if _SUBAGENT_ID_PATTERN.fullmatch(subagent_id):
        return subagent_id
    if not owner.session_id or not _LOOKUP_PATTERN.fullmatch(subagent_id):
        raise SubagentSessionError(_UNAVAILABLE)

    def resolve() -> str:
        prefix = subagent_id[:8]
        owned = _owned_prefix_matches(
            prefix,
            owner=owner,
            runtime_paths=runtime_paths,
            depth=depth,
            exclude_workflow=exclude_workflow,
        )
        matches = [candidate for candidate in owned if candidate.startswith(subagent_id)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            msg = f'Subagent ID prefix "{subagent_id}" matches several subagents in this conversation: {", ".join(matches)}. Pass the full ID.'
            raise SubagentSessionError(msg)
        raise _unavailable_error(prefix, owned)

    return await asyncio.to_thread(resolve)


async def load_subagent(
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    exclude_workflow: bool = False,
) -> DelegationChild:
    """Resolve an authorized conversation handle without claiming another turn."""
    path = _path(subagent_id, runtime_paths)
    child: DelegationChild | None = None
    with suppress(SubagentSessionError):
        child = await asyncio.to_thread(_read, path, owner)
    if child is None or not _matches_scope(child, subagent_id, owner, depth):
        prefix = subagent_id[:8]
        owned = (
            await asyncio.to_thread(
                _owned_prefix_matches,
                prefix,
                owner=owner,
                runtime_paths=runtime_paths,
                depth=depth,
                exclude_workflow=exclude_workflow,
            )
            if owner.session_id
            else []
        )
        raise _unavailable_error(prefix, [match for match in owned if match != subagent_id])
    if exclude_workflow and child.workflow_run_id is not None:
        raise SubagentSessionError(_UNAVAILABLE)
    if any(name not in config.agents for name in child.storage_bindings):
        msg = "Subagent target or caller is no longer configured."
        raise SubagentSessionError(msg, unavailable=False)
    if child.storage_bindings != freeze_delegation_storage(config, child.storage_bindings):
        msg = "Subagent storage scope changed; start a new subagent."
        raise SubagentSessionError(msg, unavailable=False)
    return child


async def load_retained_subagent_turn(child: DelegationChild, runtime_paths: RuntimePaths) -> DelegationChild | None:
    """Read a trusted wait's latest attempt without crossing into a later follow-up."""
    path = _path(child.subagent_id, runtime_paths)

    def read() -> DelegationChild | None:
        if not path.exists():
            return None
        retained = DelegationChild.from_dict(json.loads(path.read_text())["child"])
        return retained if retained.delegation_id == child.delegation_id else None

    return await asyncio.to_thread(read)


async def load_owned_subagent_turn(
    child: DelegationChild,
    *,
    owners: Collection[ToolExecutionIdentity],
    parent_run_id: str,
    runtime_paths: RuntimePaths,
) -> tuple[DelegationChild, ToolExecutionIdentity] | None:
    """Resolve a worker-stored reference through its primary-owned parent and requirement, returning its matched owner."""
    expected_owners = [(subagent_owner(owner), owner) for owner in owners if owner.session_id]
    if not isinstance(parent_run_id, str) or not parent_run_id or not expected_owners:
        return None

    def read() -> tuple[DelegationChild, ToolExecutionIdentity] | None:
        try:
            payload = json.loads(_path(child.subagent_id, runtime_paths).read_text())
            if not isinstance(payload, dict) or payload.get("parent_run_id") != parent_run_id:
                return None
            matched_owner = next(
                (owner for expected, owner in expected_owners if payload.get("owner") == expected),
                None,
            )
            if matched_owner is None:
                return None
            retained = DelegationChild.from_dict(payload["child"])
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return None
        if (
            retained.subagent_id == child.subagent_id
            and retained.delegation_id == child.delegation_id
            and retained.parent_requirement_id
            and retained.parent_requirement_id == child.parent_requirement_id
        ):
            return retained, matched_owner
        return None

    return await asyncio.to_thread(read)


async def load_paused_child_tools(child: DelegationChild, runtime_paths: RuntimePaths) -> PausedChildTools:
    """Read tool state after reserving the caller's exact turn, never from agent run metadata."""
    path = _path(child.subagent_id, runtime_paths)

    def read() -> PausedChildTools:
        if path.exists():
            payload = json.loads(path.read_text())
            if payload["child"]["delegation_id"] == child.delegation_id:
                return PausedChildTools(
                    tuple(payload.get("child_attachment_ids", ())),
                    parse_parent_channel(payload.get(PARENT_CHANNEL_KEY)),
                )
        return PausedChildTools()

    return await asyncio.to_thread(read)


@contextmanager
def subagent_recovery_lock(subagent_id: str, runtime_paths: RuntimePaths) -> Iterator[bool]:
    """Recover only while no process is executing or claiming a turn on this handle."""
    path = _path(subagent_id, runtime_paths)
    # A job stopped before its child first claimed liveness may recover a handle no turn has created yet.
    create_directory_durable(path.parent, mode=0o700)
    with path.with_suffix(".active.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


@asynccontextmanager
async def subagent_liveness(child: DelegationChild, runtime_paths: RuntimePaths) -> AsyncIterator[None]:
    """Hold an OS-released liveness claim from reservation through child settlement."""
    path = _path(child.subagent_id, runtime_paths)
    create_directory_durable(path.parent, mode=0o700)
    with path.with_suffix(".active.lock").open("a+") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.01)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


async def reserve_subagent_turn(  # noqa: C901
    child: DelegationChild,
    *,
    owner: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
    parent_run_id: str | None,
    expect_existing: bool = False,
) -> DelegationChild | None:
    """Reserve a fresh turn or return the retained snapshot for exact-owner reentry."""
    path = _path(child.subagent_id, runtime_paths)
    if expect_existing and (not isinstance(parent_run_id, str) or not parent_run_id or not path.exists()):
        raise SubagentSessionError(_UNAVAILABLE)

    def reserve() -> DelegationChild | None:
        create_directory_durable(path.parent, mode=0o700)
        with advisory_file_lock(path.with_suffix(".lock")):
            if path.exists():
                payload = _read_owned_payload(path, owner)
                previous = DelegationChild.from_dict(payload["child"])
                expected_worker = (
                    previous.dedicated_worker,
                    previous.worker_resource_profile,
                    previous.worker_sandbox,
                )
                actual_worker = (
                    child.dedicated_worker,
                    child.worker_resource_profile,
                    child.worker_sandbox,
                )
                reentry = previous.delegation_id == child.delegation_id
                if reentry:
                    if (
                        parent_run_id is not None and payload.get("parent_run_id") != parent_run_id
                    ) or previous.parent_requirement_id != child.parent_requirement_id:
                        raise SubagentSessionError(_UNAVAILABLE)
                elif expect_existing:
                    raise SubagentSessionError(_UNAVAILABLE)
                elif previous.status not in TERMINAL_CHILD_STATUSES:
                    raise SubagentSessionError(SUBAGENT_BUSY)
                elif child.previous_delegation_id != previous.delegation_id:
                    msg = "Subagent changed since this follow-up was prepared; retry the follow-up."
                    raise SubagentSessionError(msg)
                if actual_worker != expected_worker:
                    msg = "Delegation worker placement no longer matches its retained session"
                    raise RuntimeError(msg)
                if reentry:
                    return previous
            elif expect_existing or child.previous_delegation_id is not None:
                raise SubagentSessionError(_UNAVAILABLE)
            write_json_file_durable(
                path,
                {"owner": subagent_owner(owner), "parent_run_id": parent_run_id, "child": asdict(child)},
                strict_atomic_replace=True,
            )
        return None

    return await run_blocking_until_complete(reserve)


async def update_subagent_turn(
    child: DelegationChild,
    runtime_paths: RuntimePaths,
    *,
    paused_tools: PausedChildTools | None = None,
) -> None:
    """Publish a turn snapshot before propagating cancellation."""
    await run_blocking_until_complete(update_subagent_turn_sync, child, runtime_paths, paused_tools)


def update_subagent_turn_sync(
    child: DelegationChild,
    runtime_paths: RuntimePaths,
    paused_tools: PausedChildTools | None = None,
) -> None:
    """Retain the exact attempt before execution; never overwrite a newer follow-up."""
    path = _path(child.subagent_id, runtime_paths)
    with advisory_file_lock(path.with_suffix(".lock")):
        if not path.exists():
            return
        payload = json.loads(path.read_text())
        retained = payload["child"]
        if (
            retained.get("subagent_id") != child.subagent_id
            or retained.get("delegation_id") != child.delegation_id
            or retained.get("parent_requirement_id", "") != child.parent_requirement_id
        ):
            return
        payload["child"] = asdict(child)
        if paused_tools is not None:
            if paused_tools.attachment_ids:
                payload["child_attachment_ids"] = paused_tools.attachment_ids
            if paused_tools.parent_channel.next_seq > 1:
                payload[PARENT_CHANNEL_KEY] = serialize_parent_channel(paused_tools.parent_channel)
        write_json_file_durable(path, payload, strict_atomic_replace=True)
