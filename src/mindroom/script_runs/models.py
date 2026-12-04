"""Typed durable records for background Python script runs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from mindroom.turn_restrictions import TurnRestrictions
from mindroom.workers.models import process_worker_key

__all__ = [
    "TERMINAL_SCRIPT_RUN_STATES",
    "RunKind",
    "ScriptCallClaim",
    "ScriptCallRecord",
    "ScriptCallState",
    "ScriptRunRecord",
    "ScriptRunState",
    "ScriptToolGrant",
    "script_run_id_from_worker_key",
    "script_run_kind",
    "script_worker_key_belongs_to_run",
    "script_worker_key_for_run",
    "supervisor_handle_for_run",
    "utc_timestamp",
    "validated_script_run_id",
]

RunKind = Literal["script", "workflow", "script_check"]


def script_run_kind(workflow_run_id: str | None, script_check_rule_uid: str | None) -> RunKind:
    """Classify a run without storing a second discriminator alongside its owning IDs."""
    if workflow_run_id is not None:
        if script_check_rule_uid is not None:
            msg = "Cannot specify both workflow_run_id and script_check_rule_uid."
            raise ValueError(msg)
        return "workflow"
    return "script_check" if script_check_rule_uid is not None else "script"


class ScriptRunState(StrEnum):
    """Durable lifecycle states for one background script run."""

    STARTING = "starting"
    RUNNING = "running"
    EXITED = "exited"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


_ACTIVE_SCRIPT_RUN_STATES = frozenset({ScriptRunState.STARTING, ScriptRunState.RUNNING})
TERMINAL_SCRIPT_RUN_STATES = frozenset(ScriptRunState) - _ACTIVE_SCRIPT_RUN_STATES


class ScriptCallState(StrEnum):
    """Durable lifecycle states for one logical governed tool call."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    INDETERMINATE = "indeterminate"


def utc_timestamp(moment: datetime | None = None) -> str:
    """Return *moment*, or now, in the UTC form run and call timestamps are stored and compared in."""
    return (moment or datetime.now(UTC)).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class ScriptToolGrant:
    """One permitted toolkit/function pair captured at script launch."""

    toolkit_name: str
    function_name: str


@dataclass(frozen=True, slots=True)
class ScriptRunRecord:
    """Durable primary-owned state for one background script run."""

    run_id: str
    agent_name: str
    owner_user_id: str
    room_id: str
    source_digest: str
    grants: tuple[ScriptToolGrant, ...]
    token_hash: str
    preapprove_launch_grants: bool = False
    thread_root_event_id: str | None = None
    execution_identity: dict[str, object] = field(default_factory=dict)
    worker_key: str | None = None
    worker_id: str | None = None
    worker_backend_locator: str | None = None
    snapshot_locator: str | None = None
    recovery_signature: str | None = None
    workflow_run_id: str | None = None
    """The workflow run this process is an attempt of, if any."""
    script_check_rule_uid: str | None = None
    """The reactive trigger rule UID when this run is an ephemeral script_check tick."""
    name: str | None = None
    local_unsafe: bool = False
    runtime: Literal["process", "monty"] = "process"
    resource_profile: str | None = None
    resource_requests: dict[str, str] = field(default_factory=dict)
    resource_limits: dict[str, str] = field(default_factory=dict)
    max_tool_calls_per_minute: int = 30
    max_runtime_seconds: int = 24 * 60 * 60
    state: ScriptRunState = ScriptRunState.STARTING
    created_at: str = field(default_factory=utc_timestamp)
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    error: str | None = None
    output: str = ""
    cancel_requested_at: str | None = None
    cancellation_reason: str | None = None
    turn_restrictions: TurnRestrictions = field(default_factory=TurnRestrictions)

    def __post_init__(self) -> None:
        """Validate the run kind and that Monty runs do not claim process ownership."""
        kind = script_run_kind(self.workflow_run_id, self.script_check_rule_uid)
        if self.runtime == "monty" and (
            kind != "script_check" or self.local_unsafe or self.worker_key or self.worker_id
        ):
            msg = "Only a script check without process ownership may use Monty."
            raise ValueError(msg)

    @property
    def run_kind(self) -> RunKind:
        """Whether this run is a standalone script, a workflow attempt, or a scheduled check."""
        return script_run_kind(self.workflow_run_id, self.script_check_rule_uid)

    @property
    def entry(self) -> Literal["script", "workflow"]:
        """What the shim does with the source: run it as `__main__`, or hand it to the workflow SDK."""
        return "workflow" if self.run_kind == "workflow" else "script"

    def launch_allows(self, grant: ScriptToolGrant) -> bool:
        """Whether the launch lets the run call *grant*; the owner's live tools are checked at every call besides.

        A plain script may call only its launch snapshot; workflow and script_check runs answer to live tools alone.
        """
        return self.run_kind != "script" or grant in self.grants

    @property
    def accepts_calls(self) -> bool:
        """Whether the run may still start tool calls: neither revoked nor finished."""
        return self.cancel_requested_at is None and self.state in _ACTIVE_SCRIPT_RUN_STATES


@dataclass(frozen=True, slots=True)
class ScriptCallRecord:
    """Durable receipt for exactly one logical script tool call."""

    run_id: str
    call_id: str
    grant: ScriptToolGrant
    arguments_digest: str
    state: ScriptCallState
    created_at: str
    result: object | None = None
    error: object | None = None
    effect_started_at: str | None = None
    """Set after hooks and approval, right before the tool is invoked; unset, the call provably never ran."""
    metadata: dict[str, object] | None = None
    """Structured facts the tool reported about its result, such as a command's `exit_code`."""


@dataclass(frozen=True, slots=True)
class ScriptCallClaim:
    """Result of atomically claiming a logical script call."""

    call: ScriptCallRecord
    created: bool


_SCRIPT_RUN_ID_RE = re.compile(r"script-[0-9a-f]{32}")


def validated_script_run_id(run_id: str) -> str:
    """Return *run_id* when it has the generated form, else raise `ValueError`."""
    if _SCRIPT_RUN_ID_RE.fullmatch(run_id) is None:
        msg = "Script run ID must be script- followed by 32 lowercase hexadecimal characters."
        raise ValueError(msg)
    return run_id


def supervisor_handle_for_run(run_id: str) -> str:
    """Derive the sole valid shell-supervisor handle for a generated script run."""
    return f"shell:{validated_script_run_id(run_id).removeprefix('script-')}"


def script_worker_key_for_run(base_worker_key: str, run_id: str) -> str:
    """Derive one run-pinned user-agent worker key while keeping the agent final."""
    process_id = UUID(hex=validated_script_run_id(run_id).removeprefix("script-"))
    return process_worker_key(base_worker_key, process_id=process_id)


def script_worker_key_belongs_to_run(worker_key: str, run_id: str) -> bool:
    """Return whether *worker_key* is the exact user-agent key pinned to *run_id*."""
    return script_run_id_from_worker_key(worker_key) == run_id


def script_run_id_from_worker_key(worker_key: str) -> str | None:
    """Return the run ID encoded by a valid run-pinned script worker key."""
    parts = worker_key.split(":")
    if len(parts) < 6:
        return None
    run_id = parts[-2]
    base_worker_key = ":".join((*parts[:-2], parts[-1]))
    try:
        return run_id if script_worker_key_for_run(base_worker_key, run_id) == worker_key else None
    except ValueError:
        return None
