"""The durable row and identity of every gated tool call.

A paused reply owns the calls of each of its generations; a detached run (a
background job, a background script, or a scheduled task) owns its calls at
generation 0. A policy decision is stored with the call when a paused generation
is inserted; every later decision goes through ``approval_decisions.resolve_call``:
card clicks, timed grants, deadlines, failure settlement, detached settlement,
scheduled withdrawal, and both departure paths, so a card's terminal edit and
its call's decision cannot disagree.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .backend import Row, Transaction

__all__ = [
    "JOB_ENDED_REASON",
    "JOB_RUN_PREFIX",
    "LIVE_CARD",
    "REPLY_STOPPED_REASON",
    "ApprovalCall",
    "ApprovalDecision",
    "BackgroundApprovalDecision",
    "CallKey",
    "DecisionStatus",
    "OwnerKind",
    "approval_arguments_digest",
    "delete_reply_calls",
    "detached_arguments_match",
    "detached_decision",
    "insert_detached",
    "insert_reply_generation",
    "prune",
    "reply_call",
    "reply_call_rows",
    "set_approver",
    "tool_job_run_id",
    "undecided_tool_call_ids",
]

type OwnerKind = Literal["reply", "job", "script", "scheduled"]
type DecisionStatus = Literal["approved", "denied", "expired"]

# What a job's pending cards say once the job ends without a decision, whether it was stopped or a restart ended it.
JOB_ENDED_REASON = "The background job asking for this approval ended before a decision."
# What they say when a Stop on the reply that started the job ended it.
REPLY_STOPPED_REASON = "The reply that started this job was stopped, so this call did not run."
JOB_RUN_PREFIX = "tool-job:"


class ApprovalDecision(StrEnum):
    """One terminal decision for an exact gated tool call."""

    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


@dataclass(frozen=True, slots=True)
class CallKey:
    """The identity of one gated call: its owner, generation, and tool call."""

    owner_id: str
    generation: int
    tool_call_id: str

    @classmethod
    def detached(cls, owner_id: str, tool_call_id: str) -> CallKey:
        """Name one call of a detached run, which owns its calls at generation 0."""
        return cls(owner_id, 0, tool_call_id)

    @classmethod
    def of_row(cls, row: Row) -> CallKey:
        """Name the call a row's ``owner_id``, ``generation``, and ``tool_call_id`` columns hold."""
        return cls(str(row["owner_id"]), int(row["generation"]), str(row["tool_call_id"]))


@dataclass(frozen=True, slots=True)
class ApprovalCall:
    """One exact tool call of one paused generation."""

    tool_call_id: str
    tool_name: str
    invoking_agent: str
    expires_at_ns: int
    decision: ApprovalDecision | None = None
    reason: str | None = None
    human_approval_required: bool | None = None
    toolkit_name: str | None = None
    arguments_digest: str | None = None
    # In-memory only: a resume keeps the original worker binding when it normalizes the argument digest.
    approved_worker_digest: str | None = field(default=None, compare=False, repr=False)

    @property
    def approved(self) -> bool:
        """Whether this call's decision approved it; a denied, expired, or undecided call is not approved."""
        return self.decision is ApprovalDecision.APPROVED

    def binds_arguments(self, tool_args: Mapping[str, object] | None) -> bool:
        """Return whether these are exactly the arguments this call paused with."""
        return self.arguments_digest is not None and self.arguments_digest == approval_arguments_digest(tool_args)


@dataclass(frozen=True, slots=True)
class BackgroundApprovalDecision:
    """One durable terminal decision for an exact detached call."""

    status: DecisionStatus
    reason: str | None
    # Distinguish an authenticated denial from publication or job failure.
    answered_by_user: bool = field(default=False, compare=False)
    arguments_digest: str | None = field(default=None, compare=False)


def tool_job_run_id(job_id: str) -> str:
    """Return the detached run that owns the calls one background job asks about."""
    return JOB_RUN_PREFIX + job_id


def approval_arguments_digest(tool_args: Mapping[str, object] | None, *, placement: str | None = None) -> str:
    """Bind exact arguments and, when provided, placement in a separate digest domain."""
    args = dict(tool_args or {})
    encoded = json.dumps(
        args if placement is None else [placement, args],
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def insert_reply_generation(
    transaction: Transaction,
    principal_id: str,
    *,
    approval_id: str,
    generation: int,
    calls: tuple[ApprovalCall, ...],
) -> None:
    """Insert one paused generation's ordered calls."""
    for ordinal, call in enumerate(calls):
        transaction.execute(
            """
            INSERT INTO approval_calls (
                owner_id, generation, tool_call_id, principal_id, owner_kind, call_ordinal,
                tool_name, toolkit_name, invoking_agent, arguments_digest, human_approval_required,
                expires_at_ns, decision, reason
            ) VALUES (?, ?, ?, ?, 'reply', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                generation,
                call.tool_call_id,
                principal_id,
                ordinal,
                call.tool_name,
                call.toolkit_name,
                call.invoking_agent,
                call.arguments_digest,
                call.human_approval_required,
                call.expires_at_ns,
                None if call.decision is None else call.decision.value,
                call.reason,
            ),
        )


def reply_call_rows(transaction: Transaction, approval_ids: tuple[str, ...]) -> tuple[Row, ...]:
    """Return the calls of each paused reply's generations up to its current one, in pause order."""
    if not approval_ids:
        return ()
    placeholders = ", ".join("?" for _approval_id in approval_ids)
    return transaction.fetchall(
        f"""
        SELECT calls.owner_id, calls.generation, calls.tool_call_id, calls.tool_name, calls.invoking_agent,
               calls.expires_at_ns, calls.decision, calls.reason, calls.human_approval_required,
               calls.toolkit_name, calls.arguments_digest
        FROM approval_calls AS calls
        JOIN approval_continuations AS continuations
          ON continuations.approval_id = calls.owner_id
         AND calls.generation <= continuations.generation
        WHERE calls.owner_kind = 'reply' AND calls.owner_id IN ({placeholders})
        ORDER BY calls.owner_id/*bytes*/, calls.generation, calls.call_ordinal
        """,  # noqa: S608 - placeholders are fixed markers; values remain bound parameters
        approval_ids,
    )


def reply_call(row: Row) -> ApprovalCall:
    """Decode one stored paused-reply call."""
    return ApprovalCall(
        tool_call_id=str(row["tool_call_id"]),
        tool_name=str(row["tool_name"]),
        invoking_agent=str(row["invoking_agent"]),
        toolkit_name=cast("str | None", row["toolkit_name"]),
        arguments_digest=cast("str | None", row["arguments_digest"]),
        expires_at_ns=int(row["expires_at_ns"]),
        decision=None if row["decision"] is None else ApprovalDecision(str(row["decision"])),
        reason=cast("str | None", row["reason"]),
        human_approval_required=(
            None if row["human_approval_required"] is None else bool(row["human_approval_required"])
        ),
    )


def undecided_tool_call_ids(transaction: Transaction, *, approval_id: str, generation: int) -> tuple[str, ...]:
    """Return one paused generation's undecided calls in pause order."""
    rows = transaction.fetchall(
        """
        SELECT tool_call_id FROM approval_calls
        WHERE owner_id = ? AND generation = ? AND decision IS NULL
        ORDER BY call_ordinal
        """,
        (approval_id, generation),
    )
    return tuple(str(row["tool_call_id"]) for row in rows)


def set_approver(transaction: Transaction, call: CallKey, approver_user_id: str) -> None:
    """Name who may decide a paused call, as the request card reserved for it does."""
    transaction.execute(
        "UPDATE approval_calls SET approver_user_id = ? WHERE owner_id = ? AND generation = ? AND tool_call_id = ?",
        (approver_user_id, call.owner_id, call.generation, call.tool_call_id),
    )


def delete_reply_calls(transaction: Transaction, *, approval_id: str) -> None:
    """Delete a gone paused reply's calls that no live card shows; the rest go when their last card retires."""
    transaction.execute(
        f"""
        DELETE FROM approval_calls
        WHERE owner_kind = 'reply' AND owner_id = ?
          AND NOT {LIVE_CARD.format(calls="approval_calls")}
        """,  # noqa: S608 - a fixed predicate, not input
        (approval_id,),
    )


# A call some card that has not retired still shows, for the ``approval_calls`` row ``{calls}`` names.
LIVE_CARD = """EXISTS (
    SELECT 1 FROM approval_cards AS live
    WHERE live.owner_id = {calls}.owner_id AND live.generation = {calls}.generation
      AND live.tool_call_id = {calls}.tool_call_id AND live.retired = 0
)"""


def insert_detached(
    transaction: Transaction,
    principal_id: str,
    *,
    call: CallKey,
    owner_kind: OwnerKind,
    tool_name: str,
    invoking_agent: str,
    toolkit_name: str | None,
    approver_user_id: str,
    expires_at_ns: int,
    arguments_digest: str | None,
) -> bool:
    """Insert one detached call after the run's earlier calls, returning whether it is new."""
    inserted = transaction.fetchone(
        """
        INSERT INTO approval_calls (
            owner_id, generation, tool_call_id, principal_id, owner_kind, call_ordinal,
            tool_name, toolkit_name, invoking_agent, approver_user_id, expires_at_ns, arguments_digest
        )
        SELECT ?, ?, ?, ?, ?, COALESCE(MAX(call_ordinal) + 1, 0), ?, ?, ?, ?, ?, ?
        FROM approval_calls WHERE owner_id = ? AND generation = ?
        ON CONFLICT (owner_id, generation, tool_call_id) DO NOTHING
        RETURNING tool_call_id
        """,
        (
            call.owner_id,
            call.generation,
            call.tool_call_id,
            principal_id,
            owner_kind,
            tool_name,
            toolkit_name,
            invoking_agent,
            approver_user_id,
            expires_at_ns,
            arguments_digest,
            call.owner_id,
            call.generation,
        ),
    )
    return inserted is not None


def detached_arguments_match(
    transaction: Transaction,
    principal_id: str,
    *,
    call: CallKey,
    arguments_digest: str | None,
) -> bool:
    """Check the authenticated binding of a detached call, if it has already asked for approval."""
    row = transaction.fetchone(
        """
        SELECT arguments_digest FROM approval_calls
        WHERE principal_id = ? AND owner_id = ? AND generation = ? AND tool_call_id = ?
        """,
        (principal_id, call.owner_id, call.generation, call.tool_call_id),
    )
    return row is None or row["arguments_digest"] == arguments_digest


def detached_decision(transaction: Transaction, principal_id: str, call: CallKey) -> BackgroundApprovalDecision | None:
    """Return one detached call's decision, if it has one."""
    row = transaction.fetchone(
        """
        SELECT decision, reason, resolved_by, arguments_digest FROM approval_calls
        WHERE principal_id = ? AND owner_id = ? AND generation = ? AND tool_call_id = ?
        """,
        (principal_id, call.owner_id, call.generation, call.tool_call_id),
    )
    if row is None or row["decision"] is None:
        return None
    return BackgroundApprovalDecision(
        status=cast("DecisionStatus", str(row["decision"])),
        reason=row["reason"],
        answered_by_user=row["resolved_by"] is not None,
        arguments_digest=row["arguments_digest"],
    )


def prune(transaction: Transaction, principal_id: str, *, owner_id: str) -> bool:
    """Delete a detached run's calls once every one is decided and none has a live card."""
    blocked = transaction.fetchone(
        f"""
        SELECT 1 AS present FROM approval_calls AS calls
        WHERE calls.principal_id = ? AND calls.owner_id = ?
          AND (calls.decision IS NULL OR {LIVE_CARD.format(calls="calls")})
        LIMIT 1
        """,  # noqa: S608 - a fixed predicate, not input
        (principal_id, owner_id),
    )
    if blocked is not None:
        return False
    transaction.execute(
        "DELETE FROM approval_calls WHERE principal_id = ? AND owner_id = ?",
        (principal_id, owner_id),
    )
    return True
