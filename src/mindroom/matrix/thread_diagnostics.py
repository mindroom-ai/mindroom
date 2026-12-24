"""Shared Matrix thread-read diagnostic keys.

A leaf module so the reader that produces ``ThreadHistoryResult`` diagnostics and
``thread_membership``, which consumes them for root proofs, need not import each other.

``thread_read_source`` has one value left: ``degraded``, the empty fail-open result of a read
that could not complete. It is separate from ``thread_read_degraded`` because a caller can flag
a read degraded while still returning its content, and only the source says the content is
absent -- which is the distinction the two predicates below turn on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "THREAD_HISTORY_DEGRADED_DIAGNOSTIC",
    "THREAD_HISTORY_ROOM_RECOVERY_TRUNCATED_DIAGNOSTIC",
    "THREAD_HISTORY_SOURCE_DEGRADED",
    "THREAD_HISTORY_SOURCE_DIAGNOSTIC",
    "is_thread_history_degraded",
    "is_thread_history_source_degraded",
]

THREAD_HISTORY_SOURCE_DIAGNOSTIC = "thread_read_source"
THREAD_HISTORY_SOURCE_DEGRADED = "degraded"
THREAD_HISTORY_DEGRADED_DIAGNOSTIC = "thread_read_degraded"
# A room gap may hide redactions even if the thread walk was complete for a turn.
THREAD_HISTORY_ROOM_RECOVERY_TRUNCATED_DIAGNOSTIC = "thread_room_recovery_truncated"


@runtime_checkable
class _SupportsThreadDiagnostics(Protocol):
    """Minimal boundary-safe shape for thread histories that expose read diagnostics.

    Keep this structural to avoid importing ThreadHistoryResult here and creating a
    dependency cycle.
    """

    diagnostics: Mapping[str, object]


def is_thread_history_degraded(thread_history: object) -> bool:
    """Return whether one thread-history read explicitly degraded."""
    if not isinstance(thread_history, _SupportsThreadDiagnostics):
        return False
    diagnostics = thread_history.diagnostics
    return (
        diagnostics.get(THREAD_HISTORY_DEGRADED_DIAGNOSTIC) is True
        or diagnostics.get(THREAD_HISTORY_SOURCE_DIAGNOSTIC) == THREAD_HISTORY_SOURCE_DEGRADED
    )


def is_thread_history_source_degraded(thread_history: object) -> bool:
    """Return whether the read source itself is the explicit degraded fallback."""
    return (
        isinstance(thread_history, _SupportsThreadDiagnostics)
        and thread_history.diagnostics.get(THREAD_HISTORY_SOURCE_DIAGNOSTIC) == THREAD_HISTORY_SOURCE_DEGRADED
    )
