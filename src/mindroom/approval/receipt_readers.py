"""Bind a trusted approval receipt to the runs authorized to read it.

Background jobs can clear the binding without importing the model loop. ``mindroom.approval.receipt`` renders it
before a reader's first request.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from mindroom.event_journal.approval_calls import ApprovalCall


@dataclass(frozen=True)
class _ApprovalReceiptContext:
    """A continuation's decided calls and the run IDs allowed to read them once."""

    calls: tuple[ApprovalCall, ...]
    readers: set[str]
    sent: set[str] = field(default_factory=set)


_context: ContextVar[_ApprovalReceiptContext | None] = ContextVar(
    "approval_receipt_context",
    default=None,
)


@contextmanager
def approval_receipt_context(calls: tuple[ApprovalCall, ...], *, run_id: str) -> Generator[None]:
    """Bind all decisions for this reply in pause order; reject any call still awaiting a decision.

    The resumed run and any explicitly registered readers, such as resumed team members or a recovered CLI call's
    follow-up, read the receipt once before their first request. Newly started children and jobs do not inherit it.
    """
    pending = next((call for call in calls if call.decision is None), None)
    if pending is not None:
        msg = f"Cannot build trusted receipt for pending approval call {pending.tool_call_id!r}"
        raise ValueError(msg)
    token = _context.set(_ApprovalReceiptContext(calls=calls, readers={run_id}))
    try:
        yield
    finally:
        _context.reset(token)


def add_approval_receipt_reader(run_id: str) -> None:
    """Have run ``run_id`` read the bound approval receipt, if any."""
    receipt = _context.get()
    if receipt is not None:
        receipt.readers.add(run_id)


@contextmanager
def without_approval_receipt() -> Generator[None]:
    """Run work that outlives the bound approval continuation, such as a background job it starts, outside it.

    No run in that work reads the receipt, and naming one a reader binds nothing.
    """
    token = _context.set(None)
    try:
        yield
    finally:
        _context.reset(token)


def take_unsent_receipt(run_id: str, call_id: Callable[[str], str]) -> tuple[ApprovalCall, ...] | None:
    """Return the bound receipt's calls when run ``run_id`` reads it and has not yet, marking it read.

    Each call goes under the id ``call_id`` gives the run's own id for it, such as the id the run's request sends.
    """
    receipt = _context.get()
    if receipt is None or run_id not in receipt.readers or run_id in receipt.sent:
        return None
    receipt.sent.add(run_id)
    return tuple(replace(call, tool_call_id=call_id(call.tool_call_id)) for call in receipt.calls)


__all__ = [
    "add_approval_receipt_reader",
    "approval_receipt_context",
    "take_unsent_receipt",
    "without_approval_receipt",
]
