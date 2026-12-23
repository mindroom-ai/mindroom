"""Activation lifecycle operations inside a locked scope."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.coordination.models import (
    OWNER,
    CoordEventKind,
    CoordinationError,
    MemberStatus,
    ScopeStatus,
    StaleActivationError,
    addressed_to,
    clean_text,
)
from mindroom.coordination.transaction import ACTIVE, TERMINAL

if TYPE_CHECKING:
    from collections.abc import Collection

    from mindroom.coordination.transaction import Transaction


def transition(
    tx: Transaction,
    name: str,
    activation_id: str,
    before: MemberStatus,
    after: MemberStatus,
    *,
    subagent_id: str | None = None,
) -> None:
    """Start, pause or resume the same activation."""
    if before == MemberStatus.QUEUED:
        member = tx.fence(name, activation_id, before, MemberStatus.RUNNING)
        if member.status == MemberStatus.RUNNING:
            return
        if member.settling_activation_id is not None:
            msg = f"Previous activation is still settling for {name}"
            raise StaleActivationError(msg)
        tx.update_member(name, "status = ?, subagent_id = ?", after, clean_text(subagent_id))
    else:
        tx.fence(name, activation_id, before)
        tx.update_member(name, "status = ?", after)
    if after == MemberStatus.AWAITING_APPROVAL:
        tx.emit(CoordEventKind.APPROVAL_NEEDED, name, (OWNER,), payload={"member": name}, activation_id=activation_id)


def settle(
    tx: Transaction,
    name: str,
    activation_id: str,
    outcome: str,
    cost: float,
    summary: str | None,
    error: str | None,
) -> None:
    """Record cost, clear the fence, and queue another turn if there is late mail."""
    member = tx.fence(name, activation_id, *ACTIVE, settling=True)
    tx.update_member(name, "spent_cost_usd = spent_cost_usd + ?", cost)
    if member.settling_activation_id == activation_id:
        tx.update_member(name, "settling_activation_id = NULL")
        return
    _finish(tx, name, outcome, summary=clean_text(summary), error=clean_text(error), activation_id=activation_id)
    if outcome == MemberStatus.COMPLETED:
        mail = next(
            (
                event
                for event in tx.events(member.last_read_seq, kind=CoordEventKind.MESSAGE)
                if addressed_to(event, name)
            ),
            None,
        )
        if mail is not None and tx.claim(tx.member(name), mail.sender):
            return
    tx.check_quiescence()


def cancel(tx: Transaction, name: str, reason: str) -> None:
    """Cancel a worker and notify the workers that were waiting for it."""
    tx.require_open()
    member = tx.member(name)
    if name == OWNER:
        msg = "The owner is not a worker"
        raise CoordinationError(msg)
    if member.status not in TERMINAL:
        tx.update_member(name, "settling_activation_id = NULL")
        _finish(tx, name, "cancelled", error=clean_text(reason), activation_id=member.active_activation_id)
        if any(candidate.status == MemberStatus.PARKED for candidate in tx.members()):
            tx.check_quiescence()


def _finish(
    tx: Transaction,
    name: str,
    outcome: str,
    *,
    summary: str | None = None,
    error: str | None = None,
    activation_id: str | None = None,
) -> None:
    """End a turn and tell members waiting for it."""
    tx.update_member(
        name,
        "status = ?, active_activation_id = NULL, last_summary = ?, last_error = ?",
        outcome,
        summary,
        error,
    )
    tx.unsubscribe(name)
    tx.emit(_OUTCOME[outcome], name, body=error or summary or "", activation_id=activation_id)


def recover(tx: Transaction, continuing: Collection[str]) -> None:
    """End interrupted turns and clear abandoned settlements."""
    if tx.scope().status != ScopeStatus.OPEN:
        return
    interrupted = False
    for member in tx.members():
        active, settling = member.active_activation_id, member.settling_activation_id
        if (active is not None and active in continuing) or (settling is not None and settling in continuing):
            continue
        name = member.member_name
        if settling is not None:
            tx.update_member(name, "settling_activation_id = NULL")
        if member.status in (MemberStatus.RUNNING, MemberStatus.AWAITING_APPROVAL):
            interrupted = True
            _finish(tx, name, "failed", error="interrupted by a restart", activation_id=active)
    if interrupted:
        tx.check_quiescence()


_OUTCOME = {
    "completed": CoordEventKind.MEMBER_FINISHED,
    "failed": CoordEventKind.MEMBER_FAILED,
    "cancelled": CoordEventKind.MEMBER_CANCELLED,
}
