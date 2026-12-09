"""Runtime-owned subagent handles, separate from editable workspace audit exports."""

from __future__ import annotations

import asyncio
import fcntl
import json
import re
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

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
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "SUBAGENT_BUSY",
    "SUBAGENT_PREFIX_PATTERN",
    "PausedChildTools",
    "SubagentSessionError",
    "load_paused_child_tools",
    "load_retained_subagent_turn",
    "load_subagent",
    "reserve_subagent_turn",
    "resolve_subagent_id",
    "subagent_liveness",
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


def _owner(identity: ToolExecutionIdentity) -> dict[str, object]:
    # A root event and a later thread reply have different raw thread IDs.
    # Their canonical conversation, requester, and transport scope are identical.
    return serialize_tool_execution_identity(replace(identity, thread_id=identity.resolved_thread_id))


def _read(path: Path, owner: ToolExecutionIdentity) -> DelegationChild:
    if not owner.session_id or not path.exists():
        raise SubagentSessionError(_UNAVAILABLE)
    payload = json.loads(path.read_text())
    return _owned_child(payload, owner)


def _owned_child(payload: dict[str, Any], owner: ToolExecutionIdentity) -> DelegationChild:
    if not owner.session_id or payload["owner"] != _owner(owner):
        raise SubagentSessionError(_UNAVAILABLE)
    return DelegationChild.from_dict(payload["child"])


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


async def reserve_subagent_turn(  # noqa: C901 - the nested reservation is checked under one lock
    child: DelegationChild,
    *,
    owner: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
    allow_create: bool = True,
    parent_run_id: str | None = None,
) -> tuple[DelegationChild | None, bool]:
    """Reserve a fresh turn or return the retained turn, and report whether its parent binding is verified."""
    path = _path(child.subagent_id, runtime_paths)

    def reserve() -> tuple[DelegationChild | None, bool]:  # noqa: C901 - checks share the reservation lock
        create_directory_durable(path.parent, mode=0o700)
        with advisory_file_lock(path.with_suffix(".lock")):
            if path.exists():
                payload = json.loads(path.read_text())
                previous = _owned_child(payload, owner)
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
                if previous.delegation_id == child.delegation_id:
                    if actual_worker != expected_worker:
                        msg = "Delegation worker placement no longer matches its retained session"
                        raise RuntimeError(msg)
                    if previous.session_id != child.session_id:
                        msg = "Delegation child session no longer matches its retained session"
                        raise RuntimeError(msg)
                    if previous.child_agent_name != child.child_agent_name:
                        msg = "Delegation child target no longer matches its retained session"
                        raise RuntimeError(msg)
                    # LEGACY_COMPAT: retained subagent handles without a parent binding.
                    # Legacy format: subagent_sessions/<handle>.json omitted parent_run_id.
                    # Last legacy release: v2026.12.315; the new writer always includes the binding.
                    # Handling: resume without checkpoint I/O so stateful toolkits fail closed. Reject null/mismatch.
                    # Coverage: tests/test_delegation_execution.py::test_legacy_stateless_child_approval_survives_reconstruction
                    # and test_delegated_approval_requires_its_primary_owned_handle_before_checkpoint_io.
                    has_parent_binding = "parent_run_id" in payload
                    if parent_run_id is not None and has_parent_binding and payload["parent_run_id"] != parent_run_id:
                        msg = "Delegation child no longer matches its parent run"
                        raise RuntimeError(msg)
                    # The retained attempt supplies the run ID; the parent's snapshot may be stale.
                    return previous, parent_run_id is None or has_parent_binding
                if not allow_create:
                    msg = "Delegation child no longer matches its retained turn"
                    raise RuntimeError(msg)
                if previous.status not in TERMINAL_CHILD_STATUSES:
                    raise SubagentSessionError(SUBAGENT_BUSY)
                if child.previous_delegation_id != previous.delegation_id:
                    msg = "Subagent changed since this follow-up was prepared; retry the follow-up."
                    raise SubagentSessionError(msg)
                if actual_worker != expected_worker:
                    msg = "Delegation worker placement no longer matches its retained session"
                    raise RuntimeError(msg)
            elif not allow_create:
                msg = "Delegation child has no retained turn to resume"
                raise RuntimeError(msg)
            elif child.previous_delegation_id is not None:
                raise SubagentSessionError(_UNAVAILABLE)
            write_json_file_durable(
                path,
                {"owner": _owner(owner), "parent_run_id": parent_run_id, "child": asdict(child)},
                strict_atomic_replace=True,
            )
        return None, True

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
    *,
    allow_run_id_change: bool = False,
) -> None:
    """Update only the matching retained attempt, except when binding a new run ID at attempt start."""
    path = _path(child.subagent_id, runtime_paths)
    with advisory_file_lock(path.with_suffix(".lock")):
        if not path.exists():
            return
        payload = json.loads(path.read_text())
        stored = payload["child"]
        if (
            stored["delegation_id"] != child.delegation_id
            or stored["session_id"] != child.session_id
            or stored["child_agent_name"] != child.child_agent_name
            or (not allow_run_id_change and stored.get("run_id") != child.run_id)
        ):
            return
        payload["child"] = asdict(child)
        if paused_tools is not None:
            if paused_tools.attachment_ids:
                payload["child_attachment_ids"] = paused_tools.attachment_ids
            if paused_tools.parent_channel.next_seq > 1:
                payload[PARENT_CHANNEL_KEY] = serialize_parent_channel(paused_tools.parent_channel)
        write_json_file_durable(path, payload, strict_atomic_replace=True)
