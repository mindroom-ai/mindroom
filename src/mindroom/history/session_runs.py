"""Follow an agent's conversations in their log order, live and compacted, for background readers.

Every reader shares which turns it may read and how it finds conversations with news; each keeps its own progress. A
turn takes its place in the log when it completes, not when it was created, so a reader that follows places reads each
turn once it completes, however long it ran or waited for approval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NotRequired, TypedDict

from pydantic import FiniteFloat, NonNegativeInt, TypeAdapter

from mindroom.history.storage import has_queued_force_compaction
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.room_model_policy import RoomLockState, room_lock_state
from mindroom.session_ids import create_session_id, session_in_room
from mindroom.session_storage.store import logged_runs
from mindroom.session_storage.summary_rows import read_redaction_basis

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore, LoggedRun
    from mindroom.session_storage.summary_rows import RedactionBasis

# Which of a room's events an agent saw redacted, or None until that agent's running bot has finished its first sync.
type RedactedEventIds = Callable[[str, str, tuple[str, ...]], Awaitable[frozenset[str] | None]]
type RoomLockReader = Callable[[Config, str], Awaitable[RoomLockState]]

# A task another agent delegated runs in a session of its own, named after the delegation.
DELEGATION_SESSION_PREFIX = "delegate:"
# A durable provenance bit, even if the room unlocks before a background reader sees the run.
ROOM_MODEL_LOCKED_RUN_METADATA_KEY = "room_model_locked"
# LEGACY_COMPAT: Historical Dynamic Workflow participant sessions in existing conversation stores.
# Legacy format: Pre-removal Dynamic Workflow participants used session IDs containing `:dynamic_workflow:`.
# Last legacy release: v2026.11.590; replacement: unreleased; deleted the Dynamic Workflows engine.
# Handling: Keep skipping `:dynamic_workflow:` sessions in `updated_sessions` so old stores never surface them.
# Coverage: tests/test_history_session_runs.py::test_updated_sessions_lists_sessions_changed_after_the_cursor.
_WORKFLOW_SESSION_MARKER = ":dynamic_workflow:"


class Cursor(TypedDict):
    """What every reader keeps of one conversation besides its own progress; each reader extends it."""

    # The conversation's update time once every new turn in it was read.
    updated_at: int
    # Consecutive failures, which set the backoff.
    failures: NonNegativeInt
    # When the current failures began, so a reader can give up on turns that keep failing.
    failing_since: FiniteFloat
    retry_at: FiniteFloat
    quiet_basis: NotRequired[int]  # Session update time for a quiet deadline, absent for failure backoff.


class IdleEntityProgress(TypedDict):
    """Per-entity idle sweep progress, partitioned by storage scope."""

    restarted_at: int | None
    scopes: dict[str, dict[str, Cursor]]
    watermarks: dict[str, int]


class IdleCompactionState(TypedDict):
    """Persisted idle sweep progress, including opt-out markers for retired entities."""

    started_at: int
    entities: dict[str, IdleEntityProgress | None]


_IDLE_STATE: TypeAdapter[IdleCompactionState] = TypeAdapter(IdleCompactionState)


def parse_idle_compaction_state(payload: bytes) -> IdleCompactionState:
    """Read the current idle sweep format without coercing malformed progress."""
    return _IDLE_STATE.validate_json(payload, strict=True, extra="forbid")


def reconcile_idle_entities(
    previous: Mapping[str, IdleEntityProgress | None],
    enabled: Mapping[str, bool],
    *,
    restart_at: int,
    reset_quiet: bool,
) -> dict[str, IdleEntityProgress | None]:
    """Clear active quiet waits on reload and mark retired entities so they start a fresh watch."""
    entities = {name: previous.get(name) if enabled.get(name) else None for name in (*enabled, *previous)}
    for name, active in enabled.items():
        if not active:
            continue
        if (progress := entities[name]) is None:
            since = restart_at if name in previous else None
            entities[name] = IdleEntityProgress(restarted_at=since, scopes={}, watermarks={})
        elif reset_quiet:
            for sessions in progress["scopes"].values():
                for cursor in sessions.values():
                    if cursor.pop("quiet_basis", None) is not None or not cursor["failures"]:
                        cursor["retry_at"] = 0
    return entities


def matrix_location(session_id: str, runs: Sequence[AnyRunRecord]) -> tuple[str, str | None, str | None] | None:
    """Return the Matrix room, thread and latest requester if the runs agree with the session ID."""
    for run in reversed(runs):
        metadata = run.metadata or {}
        room_id, requester_id = metadata.get("room_id"), metadata.get("requester_id")
        if not isinstance(room_id, str) or not room_id:
            continue
        thread_id = session_id.removeprefix(f"{room_id}:") if session_id.startswith(f"{room_id}:") else None
        if (thread_id is None or thread_id.startswith("$")) and create_session_id(room_id, thread_id) == session_id:
            return room_id, thread_id, requester_id if isinstance(requester_id, str) else None
        break
    return None


@dataclass(frozen=True)
class DueConversation:
    """A quiet conversation updated since its reader last caught up: its Matrix turns and what a redaction would cut.

    Both come from one snapshot of the conversation's log, so a cut that lands after it cannot make them disagree.
    """

    session_id: str
    updated_at: int
    turns: list[LoggedRun]
    redaction: RedactionBasis


async def conversation_room_lock(
    conversation: DueConversation,
    config: Config,
    runtime_paths: RuntimePaths,
    reader: RoomLockReader | None,
) -> RoomLockState:
    """Check the conversation's room before a background reader sends its turns to a shared store."""
    room_id = (conversation.turns[0].run.metadata or {}).get("room_id")
    # Delegated runs record the room in metadata rather than in their session key.
    if not isinstance(room_id, str) or not (
        session_in_room(conversation.session_id, room_id)
        or conversation.session_id.startswith(DELEGATION_SESSION_PREFIX)
    ):
        return RoomLockState.UNVERIFIED
    return room_lock_state(config, runtime_paths, room_id) if reader is None else await reader(config, room_id)


@dataclass(frozen=True)
class _UnreadableConversation:
    """A due conversation whose turns could not be read, for its reader to back off."""

    session_id: str
    updated_at: int
    error: Exception


@dataclass
class _DueScan:
    """The conversations one listing found for a reader."""

    due: list[DueConversation] = field(default_factory=list)
    # ``(session_id, updated_at)`` of due conversations without Matrix turns, which the reader records as caught up.
    empty: list[tuple[str, int]] = field(default_factory=list)
    unreadable: list[_UnreadableConversation] = field(default_factory=list)


def updated_sessions(storage: ConversationStore, *, since: int) -> list[tuple[str, int]]:
    """Return ``(session_id, updated_at)`` of ``storage``'s conversations updated after ``since``, oldest first."""
    return [
        (session_id, updated_at)
        for session_id, updated_at in storage.list_updated_sessions(since=since)
        if _WORKFLOW_SESSION_MARKER not in session_id
    ]


def scan_idle_sessions(
    storage: ConversationStore,
    cursors: Mapping[str, Cursor],
    *,
    watermark: int,
    now: float,
    stale_before: int,
    contact: Callable[[str], bool] | None,
) -> tuple[int, list[tuple[str, int]]]:
    """Return the due sessions and a watermark that retires only an expired, caught-up prefix."""
    due = []
    floor = stale_before
    for session_id, updated_at in updated_sessions(storage, since=watermark - 1):
        if session_id.startswith(DELEGATION_SESSION_PREFIX) or (contact is not None and contact(session_id)):
            continue
        cursor = cursors.get(session_id)
        if cursor is not None and cursor["updated_at"] >= updated_at:
            continue
        forced = has_queued_force_compaction(storage, session_id)
        if forced and updated_at < stale_before:
            continue  # Foreground compaction still owns it, but it no longer pins idle progress.
        floor = min(floor, updated_at)
        if not forced and (
            cursor is None or cursor["retry_at"] <= now or cursor.get("quiet_basis", updated_at) < updated_at
        ):
            due.append((session_id, updated_at))
    return max(watermark, floor), due


def retire_idle_cursors(cursors: dict[str, Cursor], before: int) -> None:
    """Forget caught-up snapshots below the watermark without dropping backoff or quiet waits."""
    for session_id, cursor in cursors.copy().items():
        if cursor["updated_at"] < before and not (cursor["retry_at"] or cursor["failures"]):
            del cursors[session_id]


def matrix_turns(storage: ConversationStore, session_id: str) -> list[LoggedRun]:
    """Return the session's top-level Matrix turns that completed or wait for approval, live and compacted, in log order.

    Readers read completed turns only; a turn waiting for approval takes a later place once it completes.
    """
    # A loaded session holds only the runs after the latest summary row, so the whole run log is read instead.
    return _matrix_turns(storage.logged_runs(session_id))


def _read_conversation(
    storage: ConversationStore,
    session_id: str,
    *,
    agent_name: str,
    updated_at: int,
) -> DueConversation:
    """Read a conversation's Matrix turns and what a redaction would cut of the agent's history, in one snapshot."""
    with storage.transaction(write=False) as connection:
        logged = logged_runs(connection, storage.names, session_id)
        redaction = read_redaction_basis(
            connection,
            storage.names,
            session_id=session_id,
            scope_key=HistoryScope(kind="agent", scope_id=agent_name).key,
        )
    return DueConversation(session_id, updated_at, _matrix_turns(logged), redaction)


def _matrix_turns(logged: Sequence[LoggedRun]) -> list[LoggedRun]:
    return [
        turn
        for turn in logged
        if isinstance(turn.run, RunRecord)
        and turn.run.status in (RunStatus.completed, RunStatus.paused)
        and (turn.run.metadata or {}).get("room_id")
    ]


def start_seq(turns: Sequence[LoggedRun], older: Callable[[AnyRunRecord], bool]) -> int:
    """Return the place a conversation never read starts after, so its completed turns that are not ``older`` are read.

    A turn that is ``older`` but completes later, such as one approved after the start, takes a later place and is read.
    """
    newer = [turn.seq for turn in turns if turn.run.status == RunStatus.completed and not older(turn.run)]
    if newer:
        return min(newer) - 1
    return turns[-1].seq if turns else 0


def due_conversations(
    storage: ConversationStore,
    cursors: Mapping[str, Cursor],
    *,
    agent_name: str,
    since: int,
    now: float,
    idle_seconds: float,
    limit: int,
    skip: Callable[[str], bool] = lambda _session_id: False,
) -> _DueScan:
    """Return up to ``limit`` conversations updated after ``since`` and quiet for ``idle_seconds`` that have news.

    A conversation has news when it was updated after its cursor caught up and its cursor waits for no retry.
    Conversations ``skip`` names are left out, and ones without Matrix turns, such as conversations through the
    OpenAI-compatible API, take no place among the ``limit``.
    """
    scan = _DueScan()
    # At least a second, so a conversation updated after a pass always carries a later update time than it had then.
    idle_seconds = max(idle_seconds, 1)
    for session_id, updated_at in updated_sessions(storage, since=since):
        if len(scan.due) >= limit:
            break
        cursor = cursors.get(session_id)
        if (
            skip(session_id)
            or now - updated_at < idle_seconds
            or (cursor is not None and (cursor["retry_at"] > now or updated_at <= cursor["updated_at"]))
        ):
            continue
        try:
            conversation = _read_conversation(storage, session_id, agent_name=agent_name, updated_at=updated_at)
        except Exception as exc:
            # One conversation that cannot be read must not stop the reader's others.
            scan.unreadable.append(_UnreadableConversation(session_id, updated_at, exc))
            continue
        if conversation.turns:
            scan.due.append(conversation)
        else:
            scan.empty.append((session_id, updated_at))
    return scan


def back_off(cursor: Cursor, now: float, *, first_seconds: float, max_seconds: float) -> None:
    """Count one more consecutive failure and wait twice as long as after the last one, up to ``max_seconds``."""
    cursor["failing_since"] = cursor["failing_since"] or now
    cursor["failures"] += 1
    cursor["retry_at"] = now + min(max_seconds, first_seconds * 2 ** (cursor["failures"] - 1))


def caught_up(cursor: Cursor, updated_at: int) -> None:
    """Record every new turn of a conversation updated at ``updated_at`` as read, so it waits for news."""
    cursor.update(updated_at=updated_at, failures=0, failing_since=0, retry_at=0)


def is_locked_run(run: AnyRunRecord) -> bool:
    """Whether the run processed content under a room model lock."""
    return (run.metadata or {}).get(ROOM_MODEL_LOCKED_RUN_METADATA_KEY) is True


async def unredacted(
    conversation: DueConversation,
    agent_name: str,
    redacted_event_ids: RedactedEventIds,
) -> list[LoggedRun] | None:
    """Return unredacted, shareable completed turns, or None while the agent cannot tell what was redacted.

    A redaction removes the first element of the agent's history holding the event, of any status, and everything
    after it, only when the agent next replies there, so readers skip those turns here. The cut is decided from the
    conversation's snapshot, so a reply that removed them while the journal was asked still keeps them out.
    """
    # Old-format history only: a legacy summary row (before v2026.9.315) is not consulted, so neither its removal of the
    # whole history when it may hold the event nor the retirement of legacy summaries when another element holds it
    # (which deletes the runs that folded mid-turn) is mirrored; the agent's next reply removes those turns from history.
    completed = [
        turn for turn in conversation.turns if turn.run.status == RunStatus.completed and not is_locked_run(turn.run)
    ]
    candidates = conversation.redaction.candidates()
    if not conversation.turns or not candidates:
        return completed
    # A conversation's turns all name the room its session belongs to.
    room_id = str((conversation.turns[0].run.metadata or {}).get("room_id"))
    redacted = await redacted_event_ids(agent_name, room_id, tuple(sorted(candidates)))
    if redacted is None:
        return None
    cut = conversation.redaction.first_removed_seq(redacted)
    return [turn for turn in completed if cut is None or turn.seq < cut]
