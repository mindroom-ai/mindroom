"""One shared, compare-and-swap goal slot per resolved conversation."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.goals.state import MAX_OBJECTIVE, Goal

from .identity import encode_thread_id

if TYPE_CHECKING:
    from mindroom.goals.state import Change, Outcome
    from mindroom.reply_lifecycle import Reply, SettleGoal

    from .backend import Transaction, TransactionBackend

__all__ = ["GoalStore", "finish_bound", "pause_bound"]

_COLUMNS = tuple(f.name for f in fields(Goal))
_KEY = "room_id=? AND thread_id=? AND goal_id=? AND revision=?"


def _read(tx: Transaction, room_id: str, thread_id: str) -> Goal | None:
    row = tx.fetchone("SELECT * FROM conversation_goals WHERE room_id=? AND thread_id=?", (room_id, thread_id))
    return Goal(**row) if row else None


def _save(tx: Transaction, goal: Goal, new: Goal) -> Goal | None:
    row = tx.fetchone(
        f"UPDATE conversation_goals SET {', '.join(f'{c}=?' for c in _COLUMNS)} WHERE {_KEY} RETURNING *",  # noqa: S608
        (*astuple(new), goal.room_id, goal.thread_id, goal.goal_id, goal.revision),
    )
    return Goal(**row) if row else None


def finish_bound(tx: Transaction, reply: Reply, effect: SettleGoal) -> None:
    """Commit the model outcome with its reply, never against a replaced, paused or fulfilled goal."""
    goal = _read(tx, reply.room_id, encode_thread_id(reply.thread_id))
    if not goal or goal.bound_reply_id != reply.reply_id or goal.status != "active":
        return
    if effect.action == "progress" and not goal.consecutive_empty_replies:
        return
    new = goal.transition(effect.action, effect.reason, outcome=None, reply_id=None, max_wakes=0)
    if new is not None:
        _save(tx, goal, new)


def pause_bound(tx: Transaction, reply: Reply, reason: Literal["stopped_by_user", "turn_error"]) -> None:
    """Only a user Stop can interrupt a parked goal; failures settle active work on this reply."""
    tx.execute(
        """UPDATE conversation_goals SET status='paused', reason=?, revision=revision+1, updated_at=?
        WHERE room_id=? AND thread_id=? AND bound_reply_id=?
          AND (status='active' OR (status='waiting' AND ?='stopped_by_user'))""",
        (
            reason,
            datetime.now(UTC).isoformat(),
            reply.room_id,
            encode_thread_id(reply.thread_id),
            reply.reply_id,
            reason,
        ),
    )


@dataclass(frozen=True, slots=True)
class GoalStore:
    """Shared journal operations. A conflicting writer wins; callers never retry against a different goal."""

    backend: TransactionBackend

    async def get(self, room_id: str, thread_id: str | None) -> Goal | None:
        """Read the open or last completed goal."""
        return await self.backend.read(lambda tx: _read(tx, room_id, encode_thread_id(thread_id)))

    async def start(
        self,
        room_id: str,
        thread_id: str | None,
        *,
        owner_entity: str,
        owner_entity_kind: Literal["agent", "team"],
        requester_id: str,
        objective: str,
        invocation: str,
        reply_id: str,
    ) -> Goal | None:
        """Consume a reusable slot or recover the very same start after a crash."""
        objective = objective.strip()
        if not objective or len(objective) > MAX_OBJECTIVE:
            return None
        now = datetime.now(UTC).isoformat()
        goal = Goal(
            room_id,
            encode_thread_id(thread_id),
            uuid4().hex,
            owner_entity,
            owner_entity_kind,
            requester_id,
            objective,
            invocation,
            reply_id,
            now,
            now,
        )

        def write(tx: Transaction) -> Goal | None:
            # A stop can commit between the reply claim/approval and activation.
            if tx.fetchone(
                """SELECT 1 FROM reply_messages WHERE reply_id=? AND (state<>'active' OR
                (stop_receipt_order IS NOT NULL AND
                (stop_applied_receipt_order IS NULL OR stop_applied_receipt_order < stop_receipt_order)))""",
                (reply_id,),
            ):
                return None
            tx.execute(
                f"""INSERT INTO conversation_goals ({", ".join(_COLUMNS)}) VALUES ({", ".join("?" for _ in _COLUMNS)})
                ON CONFLICT (room_id, thread_id) DO UPDATE SET {", ".join(f"{c}=excluded.{c}" for c in _COLUMNS)}
                WHERE conversation_goals.status='completed' AND conversation_goals.origin_invocation<>excluded.origin_invocation""",  # noqa: S608
                astuple(goal),
            )
            saved = _read(tx, room_id, goal.thread_id)
            expected = (invocation, owner_entity, requester_id, "active")
            if saved and (saved.origin_invocation, saved.owner_entity, saved.requester_id, saved.status) == expected:
                return saved
            return None

        return await self.backend.write(write)

    async def change(
        self,
        goal: Goal,
        action: Change,
        text: str = "",
        *,
        outcome: Outcome | None = None,
        reply_id: str | None = None,
        max_wakes: int = 10,
    ) -> Goal | None:
        """Commit only a legal transition from the caller's exact revision."""
        new = goal.transition(action, text, outcome=outcome, reply_id=reply_id, max_wakes=max_wakes)
        if new is None:
            return None

        return await self.backend.write(lambda tx: _save(tx, goal, new))

    async def clear(self, goal: Goal) -> bool:
        """Remove only the selected revision, including a completed one."""
        return await self.backend.write(
            lambda tx: (
                tx.fetchone(
                    f"DELETE FROM conversation_goals WHERE {_KEY} RETURNING goal_id",  # noqa: S608
                    (goal.room_id, goal.thread_id, goal.goal_id, goal.revision),
                )
                is not None
            ),
        )
