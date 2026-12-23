"""Activation lifecycle operations inside a locked scope."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.coordination.models import (
    OWNER,
    CoordEventKind,
    Effects,
    MemberNotFoundError,
    MemberStatus,
    ScopeStatus,
    StaleActivationError,
    WakeClaim,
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
) -> Effects:
    """Start, pause or resume the same activation."""
    if before == MemberStatus.QUEUED:
        member = tx.fence(name, activation_id, before, MemberStatus.RUNNING)
        if member.status == MemberStatus.RUNNING:
            return Effects()
        if member.settling_activation_id is not None:
            msg = f"Previous activation is still settling for {name}"
            raise StaleActivationError(msg)
        tx.update_member(name, "status = ?, subagent_id = ?", after, clean_text(subagent_id))
    else:
        tx.fence(name, activation_id, before)
        tx.update_member(name, "status = ?", after)
    if after == MemberStatus.AWAITING_APPROVAL:
        tx.emit(CoordEventKind.APPROVAL_NEEDED, name, (OWNER,), payload={"member": name}, activation_id=activation_id)
    return tx.result(Effects())


def settle(
    tx: Transaction,
    name: str,
    activation_id: str,
    outcome: str,
    cost: float,
    summary: str | None,
    error: str | None,
) -> Effects:
    """Record cost, clear the fence, and queue another turn if there is late mail."""
    tx.require_open(activation_id)
    try:
        member = tx.member(name)
    except MemberNotFoundError as exc:
        raise StaleActivationError(str(exc)) from exc
    settling = member.settling_activation_id == activation_id
    if not settling:
        tx.fence(name, activation_id, *ACTIVE)
    tx.update_scope("spent_cost_usd = spent_cost_usd + ?", cost)
    tx.update_member(name, "spent_cost_usd = spent_cost_usd + ?", cost)
    if settling:
        tx.update_member(name, "settling_activation_id = NULL")
        if member.active_activation_id is not None and member.status == MemberStatus.QUEUED:
            tx.claims.append(WakeClaim(tx.scope_id, name, member.active_activation_id, member.generation))
    else:
        _finish(tx, name, outcome, summary=clean_text(summary), error=clean_text(error), activation_id=activation_id)
        if outcome == MemberStatus.COMPLETED:
            after, _ = tx.cursor(name)
            mail = next(
                (event for event in tx.events(after, kind=CoordEventKind.MESSAGE) if addressed_to(event, name)),
                None,
            )
            if mail is not None:
                tx.claim(tx.member(name), mail.sender)
        if tx.member(name).status != MemberStatus.QUEUED:
            tx.check_quiescence()
    return tx.result(Effects())


def cancel(tx: Transaction, name: str, reason: str) -> Effects:
    """Cancel a worker and notify the workers that were waiting for it."""
    tx.require_open()
    member = tx.member(name)
    if name == OWNER:
        msg = "The owner is not a worker"
        raise StaleActivationError(msg)
    if member.status not in TERMINAL:
        tx.update_member(name, "settling_activation_id = NULL")
        _finish(tx, name, "cancelled", error=clean_text(reason), activation_id=member.active_activation_id)
        if any(candidate.status == MemberStatus.PARKED for candidate in tx.members()):
            tx.check_quiescence()
    return tx.result(Effects())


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
        "status = ?, active_activation_id = NULL, generation = generation + 1, last_summary = ?, last_error = ?",
        outcome,
        summary,
        error,
    )
    tx.unsubscribe(name)
    tx.emit(_OUTCOME[outcome], name, body=error or summary or "", activation_id=activation_id)


def recover(tx: Transaction, continuing: Collection[str]) -> Effects:
    """End interrupted turns and recover the remaining dispatchable claims."""
    if tx.scope().status != ScopeStatus.OPEN:
        return Effects()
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
    tx.claims[:] = [
        WakeClaim(tx.scope_id, member.member_name, active, member.generation)
        for member in tx.members()
        if member.status == MemberStatus.QUEUED
        and member.settling_activation_id is None
        and (active := member.active_activation_id) is not None
        and active not in continuing
    ]
    return tx.result(Effects())


_OUTCOME = {
    "completed": CoordEventKind.MEMBER_FINISHED,
    "failed": CoordEventKind.MEMBER_FAILED,
    "cancelled": CoordEventKind.MEMBER_CANCELLED,
}
