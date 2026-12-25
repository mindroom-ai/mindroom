"""One shared, compare-and-swap goal slot per resolved conversation."""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.goal_rules import OUTCOMES, Action, Outcome, objective_error
from mindroom.reply_lifecycle import ReplyState
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY

from .identity import agent_of_principal, encode_thread_id
from .turn_rows import redacted_events

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.reply_lifecycle import Reply, SettleGoal
    from mindroom.response_sources import ResponseSources

    from .backend import Row, Transaction, TransactionBackend

__all__ = [
    "Goal",
    "GoalStore",
    "finish_bound",
    "halt",
    "pause_bound",
]

type _Change = Action | Literal["resume", "bind", "wake", "empty", "progress"]


@dataclass(frozen=True, slots=True)
class Goal:
    """One revision. Neither this snapshot nor a saved model run conveys write authority."""

    room_id: str
    thread_id: str
    goal_id: str
    owner_entity: str
    owner_entity_kind: Literal["agent", "team"]
    requester_id: str
    objective: str
    origin_invocation: str
    bound_reply_id: str
    created_at: str
    updated_at: str
    status: Literal["active", "waiting", "paused", "completed"] = "active"
    revision: int = 1
    outcome: Outcome | None = None
    reason: str | None = None
    auto_wake_count: int = 0
    consecutive_empty_replies: int = 0
    last_wake_at: str | None = None
    completed_at: str | None = None
    requester_wait_after_receipt: int | None = None
    # Snapshot under the reply lock: a delivered answer necessarily advanced past this write sequence.
    requester_wait_reply_sequence: int | None = None

    @property
    def waiting_for_requester(self) -> bool:
        """Only a wait with a receipt boundary awaits the requester."""
        return self.status == "waiting" and self.requester_wait_after_receipt is not None

    def transition(  # noqa: PLR0911 - one arm per legal edge
        self,
        action: _Change,
        text: str,
        *,
        outcome: Outcome | None,
        reply_id: str | None,
        max_wakes: int,
    ) -> Goal | None:
        """Compute the next revision, rejecting invalid edges rather than silently reviving a goal."""
        if self.status == "completed":
            return None
        now = datetime.now(UTC).isoformat()
        new = replace(
            self,
            revision=self.revision + 1,
            updated_at=now,
            bound_reply_id=reply_id or self.bound_reply_id,
            requester_wait_after_receipt=None,
            requester_wait_reply_sequence=None,
        )
        text = text.strip()
        match action:
            case "resume" if self.status in {"paused", "waiting"}:
                return replace(new, status="active", reason=None, auto_wake_count=0, consecutive_empty_replies=0)
            case "pause" if self.status != "paused" and text:
                return replace(new, status="paused", reason=text)
            case "bind" | "wake" if self.status != "paused" and not (action == "wake" and self.waiting_for_requester):
                if action == "wake":
                    if self.auto_wake_count >= max_wakes:
                        return replace(new, status="paused", reason="wake_limit")
                    new = replace(new, auto_wake_count=self.auto_wake_count + 1, last_wake_at=now)
                return replace(new, status="active", reason=None)
            case "wait" | "wait_requester" if self.status == "active" and text:
                return replace(new, status="waiting", reason=text, consecutive_empty_replies=0)
            case "complete" if self.status == "active" and outcome in OUTCOMES:
                return replace(new, status="completed", outcome=outcome, completed_at=now, reason=text or None)
            case "empty" | "progress" if self.status == "active":
                count = self.consecutive_empty_replies + 1 if action == "empty" else 0
                new = replace(new, consecutive_empty_replies=count)
                return replace(new, status="paused", reason="empty_replies") if count >= 2 else new
        return None


_COLUMNS = tuple(f.name for f in fields(Goal))
_KEY = "room_id=? AND thread_id=? AND goal_id=? AND revision=?"


def _lock_reply(tx: Transaction, reply_id: str) -> Row | None:
    # Lock in the same order as Stop (reply, then goal), including on PostgreSQL.
    return tx.fetchone(
        """UPDATE reply_messages SET revision=revision WHERE reply_id=?
           RETURNING state, stop_receipt_order, stop_applied_receipt_order, reply_sequence""",
        (reply_id,),
    )


def _reply_stopped(row: Row | None) -> bool:
    if row is None:
        return False
    stop, applied = row["stop_receipt_order"], row["stop_applied_receipt_order"]
    return row["state"] != "active" or (stop is not None and (applied is None or applied < stop))


def _bind_sources(tx: Transaction, goal_id: str, ids: set[str]) -> None:
    # An upsert or edited start replaces the ID; the foreign key carried the old bindings with it.
    tx.execute("DELETE FROM conversation_goal_sources WHERE goal_id=?", (goal_id,))
    for event_id in ids:
        tx.execute("INSERT INTO conversation_goal_sources (goal_id, event_id) VALUES (?, ?)", (goal_id, event_id))


def _read(tx: Transaction, room_id: str, thread_id: str) -> Goal | None:
    row = tx.fetchone("SELECT * FROM conversation_goals WHERE room_id=? AND thread_id=?", (room_id, thread_id))
    return Goal(**row) if row else None


def _save(tx: Transaction, goal: Goal, new: Goal) -> Goal | None:
    row = tx.fetchone(
        f"UPDATE conversation_goals SET {', '.join(f'{c}=?' for c in _COLUMNS)} WHERE {_KEY} RETURNING *",  # noqa: S608
        (*astuple(new), goal.room_id, goal.thread_id, goal.goal_id, goal.revision),
    )
    return Goal(**row) if row else None


def halt(tx: Transaction, goal: Goal, *, clear: bool) -> bool:
    """Clear or pause just the selected revision, in the transaction fencing its reply."""
    if clear:
        sql = f"DELETE FROM conversation_goals WHERE {_KEY} RETURNING goal_id"  # noqa: S608
        return tx.fetchone(sql, (goal.room_id, goal.thread_id, goal.goal_id, goal.revision)) is not None
    if goal.status == "paused":
        return _save(tx, goal, goal) is not None
    new = goal.transition("pause", "user_paused", outcome=None, reply_id=None, max_wakes=0)
    return new is not None and _save(tx, goal, new) is not None


def finish_bound(tx: Transaction, reply: Reply, effect: SettleGoal) -> None:
    """Commit the model outcome with its reply, never against a replaced, paused or fulfilled goal."""
    goal = _read(tx, reply.room_id, encode_thread_id(reply.thread_id))
    if not goal or goal.bound_reply_id != reply.reply_id:
        return
    action, reason = effect.action, effect.reason
    if effect.follow_up_sources is not None:
        # A clean yield leaves other goals alone.
        sources = tuple(event_id for requester, event_id in effect.follow_up_sources if requester == goal.requester_id)
        if not goal.waiting_for_requester or _has_source_after_wait(tx, goal, sources):
            return
        if sources:
            # The requester's message predates the wait, so it cannot answer the question: it continues the work.
            action, reason = "bind", ""
        elif reply.state is ReplyState.COMPLETED and effect.has_answer:
            return  # Only shown prose can carry an open question.
        else:
            action, reason = "pause", "turn_error"
    elif goal.waiting_for_requester:
        # Keep the wait only if this turn durably answered, not for a tools-only or budget-ended reply.
        if action != "pause" and effect.has_answer:
            return
        action, reason = "pause", reason or "empty_replies"
    elif goal.status != "active" or (action == "progress" and not goal.consecutive_empty_replies):
        return
    new = goal.transition(action, reason, outcome=None, reply_id=None, max_wakes=0)
    if new is not None:
        _save(tx, goal, new)


def _has_source_after_wait(tx: Transaction, goal: Goal, sources: tuple[str, ...]) -> bool:
    if goal.requester_wait_after_receipt is None or not sources:
        return False
    # Any room principal may have seen the source first, including the steward that routed it.
    placeholders = ", ".join("?" for _ in sources)
    return (
        tx.fetchone(
            f"""SELECT 1 FROM journal_events WHERE room_id=? AND event_id IN ({placeholders})
        GROUP BY event_id HAVING MIN(receipt_order)>? LIMIT 1""",  # noqa: S608
            (goal.room_id, *sources, goal.requester_wait_after_receipt),
        )
        is not None
    )


def pause_bound(
    tx: Transaction,
    reply: Reply,
    reason: Literal["stopped_by_user", "turn_error"],
    *,
    requester_only: bool = False,
    restored: bool = False,
) -> None:
    """Pause failed work or undeliverable questions; only a Stop interrupts an event wait."""
    # A restored answer is what was shown before the failed regeneration, not a new write.
    # Without a write after the wait was committed, that answer cannot contain its question.
    tx.execute(
        """UPDATE conversation_goals SET status='paused', reason=?, revision=revision+1, updated_at=?,
            requester_wait_after_receipt=NULL, requester_wait_reply_sequence=NULL
        WHERE room_id=? AND thread_id=? AND bound_reply_id=?
          AND (? = 0 OR requester_wait_after_receipt IS NOT NULL)
          AND (? = 0 OR requester_wait_reply_sequence = ?)
          AND (status='active' OR (status='waiting' AND (?='stopped_by_user' OR requester_wait_after_receipt IS NOT NULL)))""",
        (
            reason,
            datetime.now(UTC).isoformat(),
            reply.room_id,
            encode_thread_id(reply.thread_id),
            reply.reply_id,
            int(requester_only),
            int(restored),
            reply.reply_sequence,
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

    async def has_requester_reply_after_wait(self, goal: Goal, sources: tuple[str, ...]) -> bool:
        """Use the original events' first journal receipts, not the route, edit or replay receipt."""
        return await self.backend.read(lambda tx: _has_source_after_wait(tx, goal, sources))

    async def can_show(self, goal: Goal, principal_id: str) -> bool:
        """Only the owner or a principal that read every source may publish the goal text."""
        if agent_of_principal(principal_id) == goal.owner_entity:
            return True
        rows = await self.backend.read(
            lambda tx: tx.fetchall(
                """SELECT EXISTS (SELECT 1 FROM visible_messages
                WHERE principal_id=? AND room_id=? AND content_json IS NOT NULL
                AND source.event_id IN (logical_event_id, revision_event_id)) AS readable
                FROM conversation_goal_sources AS source WHERE goal_id=?""",
                (principal_id, goal.room_id, goal.goal_id),
            ),
        )
        return bool(rows) and all(row["readable"] for row in rows)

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
        sources: ResponseSources | None = None,
        run_metadata: Mapping[str, object] | None = None,
    ) -> Goal | None:
        """Consume a reusable slot or recover the very same start after a crash."""
        objective = objective.strip()
        if objective_error(objective):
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

        def claim(tx: Transaction) -> Goal | None:
            if _reply_stopped(_lock_reply(tx, reply_id)):
                return None
            tx.execute(
                f"""INSERT INTO conversation_goals ({", ".join(_COLUMNS)}) VALUES ({", ".join("?" for _ in _COLUMNS)})
                ON CONFLICT (room_id, thread_id) DO UPDATE SET {", ".join(f"{c}=excluded.{c}" for c in _COLUMNS)}
                WHERE conversation_goals.status='completed' AND conversation_goals.origin_invocation<>excluded.origin_invocation""",  # noqa: S608
                astuple(goal),
            )
            saved = _read(tx, room_id, goal.thread_id)
            owner = (owner_entity, owner_entity_kind, requester_id)
            if not saved or (saved.owner_entity, saved.owner_entity_kind, saved.requester_id) != owner:
                return None
            if saved.origin_invocation == invocation:
                return saved if saved.status == "active" else None
            # Matrix event IDs can contain colons. Only the final revision digest is a suffix.
            delivery, _, revision = invocation.rpartition(":")
            if (
                saved.status in {"active", "waiting"}
                and saved.bound_reply_id == reply_id
                and delivery
                and len(revision) == 64
                and delivery in (saved.origin_invocation, saved.origin_invocation.rpartition(":")[0])
            ):
                return _save(tx, saved, goal)
            return None

        def write(tx: Transaction) -> Goal | None:
            # Keep the original sources across later wakes, including coalesced messages and edit events.
            ids = (
                {invocation}
                if sources is None
                else {
                    *sources.logical_source_event_ids,
                    *sources.discovery_event_ids,
                    *sources.pending_event_ids,
                }
            )
            # Edits selected while queued only appear in the turn's revision metadata.
            revisions = (run_metadata or {}).get(MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY)
            if isinstance(revisions, dict):
                ids.update(event_id for _, event_id in revisions.values())
            saved = None if redacted_events(tx, owner_entity, room_id, ids) else claim(tx)
            if saved and saved.goal_id == goal.goal_id:
                _bind_sources(tx, goal.goal_id, ids)
            return saved

        return await self.backend.write(write)

    async def change(
        self,
        goal: Goal,
        action: _Change,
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

        def write(tx: Transaction) -> Goal | None:
            # Serialize the wait with a terminal reply exit, even when only the existing binding is used.
            guarded_reply = new.bound_reply_id if action == "wait_requester" else reply_id
            reply = None if guarded_reply is None else _lock_reply(tx, guarded_reply)
            if _reply_stopped(reply):
                return None
            if action == "wait_requester":
                row = tx.fetchone("SELECT COALESCE(MAX(receipt_order), 0) AS receipt FROM journal_events")
                assert row is not None  # The aggregate returns one row even in an empty journal.
                return _save(
                    tx,
                    goal,
                    replace(
                        new,
                        requester_wait_after_receipt=row["receipt"],
                        requester_wait_reply_sequence=None if reply is None else reply["reply_sequence"],
                    ),
                )
            return _save(tx, goal, new)

        return await self.backend.write(write)

    async def clear(self, goal: Goal) -> bool:
        """Remove only the selected revision, including a completed one."""
        return await self.backend.write(lambda tx: halt(tx, goal, clear=True))
