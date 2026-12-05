"""Transport-neutral facts describing incomplete room history."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = ["HistoryRecoveryOutcome", "HistoryRecoveryState", "RoomHistoryRecovery"]


class HistoryRecoveryState(StrEnum):
    """Whether a room's unknown missing interval still needs a proof walk."""

    REPAIRABLE = "repairable"
    TRUNCATED = "truncated"


@dataclass(frozen=True, slots=True)
class RoomHistoryRecovery:
    """One room's durable obligation and the widest policy spent on it."""

    room_id: str
    state: HistoryRecoveryState
    revision: int = 0
    attempted_policy_rank: int = 0
    # The room's projection generation when the obligation was read; a departure since then refuses its walk.
    projection_generation: int = 0


class HistoryRecoveryOutcome(StrEnum):
    """What one attempted settlement did to a recovery obligation."""

    REPAIRED = "repaired"
    TRUNCATED = "truncated"
    SUPERSEDED = "superseded"
