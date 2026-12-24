"""Bounded conversation reads.

Every read takes a limit. There is no API that materializes a whole room,
because the only thing standing between a busy room and an unbounded query is
whether such a call exists to be made. A thread's fingerprint reads all of one
thread's rows, but only their IDs and refresh tokens, never their content.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix_identifiers import has_agent_username
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.events import tool_markers_in_text

from .identity import agent_of_principal, decode_thread_id, encode_thread_id
from .membership_state import claim_membership_epoch, projection_generation
from .models import (
    ConversationCursor,
    ConversationPage,
    HydrationCoverage,
    RefreshRequest,
    RoomPage,
    VisibleMessage,
)
from .projection import decode_content

if TYPE_CHECKING:
    from .backend import Row, Transaction

__all__ = [
    "PAGE_CONTENT_BUDGET_BYTES",
    "ThreadActivity",
    "ThreadFingerprint",
    "conversation_hydration_coverage",
    "conversation_hydration_was_truncated",
    "conversation_is_complete",
    "conversation_is_hydrated",
    "later_message_exists",
    "latest_room_cursor",
    "latest_visible_event_id",
    "mark_conversation_hydrated",
    "publish_conversation_hydration",
    "read_conversation",
    "read_room_after",
    "revoke_room_hydration",
    "room_thread_activity",
    "thread_fingerprint",
    "visible_ai_run_id",
]

_PAGE_COLUMNS = """
    logical_event_id, room_id, thread_id, sender, created_ts,
    revision_event_id, revision_ts, content_json, refresh_token, membership_epoch, event_type
"""
# Order and stored size only, so a page is sized before any content is loaded.
# Both backends read a text value's byte length without loading the value;
# SQLite before 3.43 has no ``octet_length``, and the backend supplies one.
_PAGE_SIZE_COLUMNS = "logical_event_id, created_ts, octet_length(content_json) AS content_bytes"

# How much stored content one page loads, newest message first. A resolved
# long-text sidecar can be megabytes, and anyone who can post can make every
# message in a thread name one, so a row limit alone does not bound a read.
PAGE_CONTENT_BUDGET_BYTES = 16 * 1024 * 1024

# The version of hydration walk whose markers stand, kept per kind of
# conversation because the thread walk and the room walk change separately, and
# a new thread walk is no reason to walk every room again.
#
# Thread walk 1 looks up the edits of every message a thread walk left
# mid-stream, which a recursive relations walk can miss. Thread walk 2 also
# looks up every reply's edits after a walk that stopped above them, and moving
# to it walks every thread once more on its next read. That gives a thread
# walked before the Tuwunel fork served recursive relations whole and in order
# (v1.9.4-mindroom.17) back the ordinary edits that older paging dropped.
#
# Native poll starts are visible history. Walk rooms and threads again once
# so markers from walks that skipped polls cannot certify complete context.
_THREAD_WALK_VERSION = 3
_ROOM_WALK_VERSION = 2

# What the loaded rows of one page may decode to, estimated before decoding.
# Prose decodes to about its stored size, but every JSON value becomes a Python
# object: a string or number of a few bytes takes 35 to 55 bytes once decoded,
# an array about 70 and an object about 190, so a list of short values decodes
# to about 10 times its size and nested empty containers to over 40. Weighing
# every structural array, object and separator keeps such shapes near their
# estimate. Measured worst: a dict just past a hash table resize with
# one-character non-ASCII keys and values holds about 1.25 times it, and a page
# of those peaks near 1.35 times this bound; a list of one-character non-ASCII
# strings holds about 1.05 times it. Meanwhile 16 MiB of prose and tool traces,
# including spaced JSON text inside their strings as tool previews write it,
# stays under this bound. Strings holding a character outside the Basic
# Multilingual Plane decode at 4 bytes per character, so a page of them can
# reach about twice this bound before the byte budget stops it.
_PAGE_DECODED_BUDGET_BYTES = 64 * 1024 * 1024
_DECODED_BYTES_PER_ARRAY = 96
_DECODED_BYTES_PER_OBJECT = 192
_DECODED_BYTES_PER_SEPARATOR = 56

# Everything older than one page's last row, spelled as a row value.
#
# The disjunction this replaces -- `created_ts < ? OR (created_ts = ? AND
# logical_event_id < ?)` -- selects exactly the same rows and is not a bound.
# Neither backend can position an index on it, so every page re-entered the
# conversation at its tip and walked forward through everything newer than the
# cursor before returning anything, making a full walk quadratic in the
# conversation. The plan still read SEARCH and the index was still covering,
# which is how it went unnoticed: the query-plan test rejects `SCAN` and
# `TEMP B-TREE`, and this was neither.
#
# Measured on this schema, SQLite 3.53.1, walking the whole conversation 500
# messages at a time at load average 13-14: 0.75 s against 0.037 s at 100,000
# messages, and 77.1 s against 0.38 s at 1,000,000 -- the export ceiling. The
# growth is the point rather than the ratio: the disjunction costs 102.9x more
# for the last 10x of messages where the row value costs 10.1x.
#
# PostgreSQL degrades further rather than less. It answers the disjunction with
# a BitmapOr feeding a Sort, giving up the index ordering as well as the bound,
# and takes the row value as `Index Only Scan Backward` with the cursor in its
# Index Cond.
#
# Shared with the query-plan test rather than copied into it, because a copy
# could go on proving that a seek is possible while this drifted back to a
# spelling that does not use one.
_CONVERSATION_CURSOR_CLAUSE = " AND (created_ts, logical_event_id) < (?, ?)"
_ROOM_CURSOR_CLAUSE = " AND (created_ts, logical_event_id) > (?, ?)"
_ROOM_UNTIL_CLAUSE = " AND created_ts <= ?"


def _excluded_event_types_clause(event_types: tuple[str, ...]) -> str:
    return f" AND event_type NOT IN ({', '.join('?' for _ in event_types)})" if event_types else ""


def visible_ai_run_id(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
) -> str | None:
    """Read a run identifier from the current visible revision, not from a row awaiting refetch."""
    row = transaction.fetchone(
        """
        SELECT content_json FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ? AND content_json IS NOT NULL
        """,
        (principal_id, room_id, event_id),
    )
    metadata = None if row is None else decode_content(row["content_json"]).get(AI_RUN_METADATA_KEY)
    run_id = metadata.get("run_id") if isinstance(metadata, dict) else None
    return run_id if isinstance(run_id, str) and run_id else None


def read_conversation(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    limit: int,
    before: ConversationCursor | None = None,
    exclude_event_types: tuple[str, ...] = (),
) -> ConversationPage:
    """Return one bounded page of a conversation, oldest first.

    A message whose visible revision was redacted is reported in
    ``refresh_pending`` and is absent from ``messages``. There is no read that
    returns it: the row's body was cleared in the same transaction that
    admitted the redaction, so no caller can serve deleted content, whether or
    not it is willing to wait for the refetch.

    A page also ends before ``limit`` once its stored content passes a fixed
    budget, and then carries a cursor exactly as a full page does. Its rows are
    sized first and only the ones that fit are loaded.

    Sizing, content, and hydration flags use the same read snapshot, so a
    later walk or room repair cannot certify this page.
    """
    if limit <= 0:
        msg = "A conversation read requires a positive limit"
        raise ValueError(msg)
    sizes = _page_rows(
        transaction,
        principal_id,
        room_id=room_id,
        thread_id=thread_id,
        limit=limit,
        before=before,
        exclude_event_types=exclude_event_types,
    )
    kept = _rows_within_content_budget(sizes)
    rows = _load_rows(transaction, principal_id, room_id=room_id, sized=sizes[:kept])
    decoded = _rows_within_decoded_budget(rows)
    trimmed = decoded < len(rows)
    rows = rows[:decoded]
    messages: list[VisibleMessage] = []
    refresh_pending: list[RefreshRequest] = []
    for row in rows:
        if row["content_json"] is None:
            refresh_pending.append(_refresh_request(transaction, principal_id, row))
            continue
        messages.append(_visible_message(row))
    next_cursor = (
        ConversationCursor(
            created_ts=int(rows[-1]["created_ts"]),
            logical_event_id=rows[-1]["logical_event_id"],
        )
        if rows and (trimmed or kept < len(sizes) or len(sizes) == limit)
        else None
    )
    hydration = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    return ConversationPage(
        messages=tuple(reversed(messages)),
        refresh_pending=tuple(refresh_pending),
        next_cursor=next_cursor,
        hydration_truncated=_hydration_was_truncated(hydration, thread_id),
        room_recovery_truncated=hydration is not None and hydration["recovery_state"] == "truncated",
    )


def read_room_after(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    after: ConversationCursor | None,
    limit: int,
    until_ts: int | None = None,
    exclude_event_types: tuple[str, ...] = (),
) -> RoomPage:
    """Return what a room holds after a cursor, every thread and the room level together, oldest first.

    ``after`` is exclusive, and ``None`` starts at the room's first message.
    ``until_ts`` leaves out messages stamped later, such as one whose sender's
    clock runs ahead; ``None`` reads up to the room's newest. ``more`` says
    whether messages follow the page's rows, past its limit or its budgets.
    Excluded event types do not count toward ``limit`` or ``more``.
    The page is bounded by ``limit`` and by the same content budgets as
    ``read_conversation``, so a caller continues from ``last_cursor``. A thread
    root has no thread relation of its own and is stored at the room level, so
    it appears once.

    The page stops at the first message whose visible revision awaits a
    refetch, so ``last_cursor`` never passes a message that is not in
    ``messages``; once the refetch resolves, a read from the same cursor
    returns it. ``refresh_pending`` names the refetches the page's rows owe.
    When the first row after ``after`` is one of them, ``messages`` is empty
    and ``last_cursor`` is ``None``, which means no progress: keep your cursor,
    never start over.
    """
    if limit <= 0:
        msg = "A room read requires a positive limit"
        raise ValueError(msg)
    cursor_clause = "" if after is None else _ROOM_CURSOR_CLAUSE
    cursor_params: tuple[object, ...] = () if after is None else (after.created_ts, after.logical_event_id)
    if until_ts is not None:
        cursor_clause += _ROOM_UNTIL_CLAUSE
        cursor_params = (*cursor_params, until_ts)
    cursor_clause += _excluded_event_types_clause(exclude_event_types)
    # One row past the limit says whether more follow.
    sizes = tuple(
        transaction.fetchall(
            f"""
            SELECT {_PAGE_SIZE_COLUMNS} FROM visible_messages
            WHERE principal_id = ? AND room_id = ?{cursor_clause}
            ORDER BY created_ts, logical_event_id
            LIMIT ?
            """,  # noqa: S608 - a fixed column list and a fixed clause, not input
            (principal_id, room_id, *cursor_params, *exclude_event_types, limit + 1),
        ),
    )
    kept = _rows_within_content_budget(sizes[:limit])
    rows = _load_rows(transaction, principal_id, room_id=room_id, sized=sizes[:kept])
    rows = rows[: _rows_within_decoded_budget(rows)]
    pending = tuple(_refresh_request(transaction, principal_id, row) for row in rows if row["content_json"] is None)
    first_pending = next((index for index, row in enumerate(rows) if row["content_json"] is None), len(rows))
    messages = tuple(_visible_message(row) for row in rows[:first_pending])
    return RoomPage(
        messages=messages,
        refresh_pending=pending,
        more=len(rows) < len(sizes),
        last_cursor=(
            ConversationCursor(created_ts=messages[-1].created_ts, logical_event_id=messages[-1].logical_event_id)
            if messages
            else None
        ),
        stopped_at=(
            ConversationCursor(
                created_ts=int(rows[first_pending]["created_ts"]),
                logical_event_id=rows[first_pending]["logical_event_id"],
            )
            if first_pending < len(rows)
            else None
        ),
    )


def latest_room_cursor(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    exclude_event_types: tuple[str, ...] = (),
) -> ConversationCursor | None:
    """Return the position of a room's newest visible message of a non-excluded type."""
    exclude_clause = _excluded_event_types_clause(exclude_event_types)
    row = transaction.fetchone(
        f"""
        SELECT created_ts, logical_event_id FROM visible_messages
        WHERE principal_id = ? AND room_id = ?{exclude_clause}
        ORDER BY created_ts DESC, logical_event_id DESC
        LIMIT 1
        """,  # noqa: S608 - generated placeholders, values still bound
        (principal_id, room_id, *exclude_event_types),
    )
    if row is None:
        return None
    return ConversationCursor(created_ts=int(row["created_ts"]), logical_event_id=row["logical_event_id"])


# The largest root a room activity read loads for a thread's title. A title is
# one cut line, but anyone who can post can make a root a resolved long-text
# sidecar.
_ROOM_ACTIVITY_TITLE_BYTES = 64 * 1024
# The largest message that counts as a summary notice. A notice holds its
# summary of at most 300 characters three times, and stored JSON escapes a
# character outside the Basic Multilingual Plane to twelve bytes, so the longest
# title takes about 12 KB.
_ROOM_ACTIVITY_SUMMARY_BYTES = 16 * 1024
# How many of a thread's newest summary notices a read loads. Anyone who can
# post can name the key, so this and the size bound keep a read's summary
# content to a few megabytes at most, however it decodes.
_ROOM_ACTIVITY_SUMMARY_LIMIT = 5
# Whether a row is a summary notice: small, and its content names the key.
# CASE fixes the order on both backends, so no larger row is searched. A `_` in
# the key also matches any character, so a caller checks the key it decodes.
_SUMMARY_ROW = "CASE WHEN octet_length(content_json) > ? THEN 0 WHEN content_json LIKE ? THEN 1 ELSE 0 END"

# The newest messages of a window, in any thread or none, without their content.
_ROOM_ACTIVITY_ROWS_SQL = f"""
    SELECT logical_event_id, thread_id, sender, created_ts, {_SUMMARY_ROW} AS is_summary
    FROM visible_messages
    WHERE principal_id = ? AND room_id = ? AND created_ts > ? AND created_ts <= ?
    ORDER BY created_ts DESC, logical_event_id DESC
    LIMIT ?
"""  # noqa: S608 - a fixed clause, not input
# One thread's newest messages in the thread index's order, which are summary
# notices, and when each was last revised.
_ROOM_ACTIVITY_TAIL_SQL = f"""
    SELECT logical_event_id, revision_ts, {_SUMMARY_ROW} AS is_summary FROM visible_messages
    WHERE principal_id = ? AND room_id = ? AND thread_id = ?
    ORDER BY created_ts DESC, logical_event_id DESC
    LIMIT ?
"""  # noqa: S608 - a fixed clause, not input


def _rows_by_id_sql(count: int) -> str:
    """Return the query loading ``count`` messages named by ID, each no larger than a size bound."""
    placeholders = ", ".join("?" for _ in range(count))
    return f"""
        SELECT {_PAGE_COLUMNS} FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id IN ({placeholders})
        AND octet_length(content_json) <= ?
    """  # noqa: S608 - a fixed column list and generated placeholders, not input


def _thread_summaries(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str,
    summary_tail: int,
    summary: tuple[int, str],
) -> tuple[VisibleMessage, ...]:
    """Return the most recently revised summary notices among one thread's newest ``summary_tail`` messages.

    They are ordered by when they were last revised, oldest first, as the title
    rules order them, so an old notice edited into the current title is kept.
    """
    flagged = [
        row
        for row in transaction.fetchall(
            _ROOM_ACTIVITY_TAIL_SQL,
            (*summary, principal_id, room_id, thread_id, summary_tail),
        )
        if row["is_summary"]
    ]
    flagged.sort(key=lambda row: (int(row["revision_ts"]), row["logical_event_id"]), reverse=True)
    newest = [row["logical_event_id"] for row in flagged[:_ROOM_ACTIVITY_SUMMARY_LIMIT]]
    if not newest:
        return ()
    rows = transaction.fetchall(
        _rows_by_id_sql(len(newest)),
        (principal_id, room_id, *newest, _ROOM_ACTIVITY_SUMMARY_BYTES),
    )
    return tuple(
        sorted(
            (_visible_message(row) for row in rows),
            key=lambda message: (message.revision_ts, message.logical_event_id),
        ),
    )


@dataclass(frozen=True, slots=True)
class _RecentMessage:
    """One message of a room activity window, without its content."""

    logical_event_id: str
    sender: str
    created_ts: int


@dataclass(frozen=True, slots=True)
class ThreadActivity:
    """One thread's messages in a room activity window, and what its title can be read from."""

    thread_id: str
    # The window's messages in this thread other than summary notices, newest first.
    recent: tuple[_RecentMessage, ...]
    # The thread's root, unless it was redacted, awaits a refetch, or is too large for a title.
    root: VisibleMessage | None
    # The most recently revised summary notices among the thread's newest messages, oldest first.
    summaries: tuple[VisibleMessage, ...]


def room_thread_activity(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    since_ts: int,
    until_ts: int,
    exclude_thread_id: str | None,
    thread_limit: int,
    row_limit: int,
    summary_tail: int,
    summary_key: str,
) -> tuple[ThreadActivity, ...]:
    """Return the threads of a room with messages stamped after ``since_ts`` up to ``until_ts``, most recent first.

    Only the newest ``row_limit`` messages of the window are counted, in any
    thread or at the room level, so a busy window costs no more than that and
    its oldest messages go uncounted. Room-level messages, ``exclude_thread_id``,
    and summary notices, the messages of at most ``_ROOM_ACTIVITY_SUMMARY_BYTES``
    whose content names ``summary_key``, are left out, and at most
    ``thread_limit`` threads are returned. For each, the root, at most
    ``_ROOM_ACTIVITY_TITLE_BYTES``, and the ``_ROOM_ACTIVITY_SUMMARY_LIMIT`` most
    recently revised summary notices among its newest ``summary_tail`` messages
    are loaded with their content; no other message's content is.
    """
    if min(thread_limit, row_limit, summary_tail) <= 0:
        msg = "A room activity read requires positive limits"
        raise ValueError(msg)
    summary = (_ROOM_ACTIVITY_SUMMARY_BYTES, f'%"{summary_key}"%')
    recent: dict[str, list[_RecentMessage]] = {}
    for row in transaction.fetchall(
        _ROOM_ACTIVITY_ROWS_SQL,
        (*summary, principal_id, room_id, since_ts, until_ts, row_limit),
    ):
        thread_id = decode_thread_id(str(row["thread_id"]))
        if (
            thread_id is None
            or row["is_summary"]
            or thread_id == exclude_thread_id
            or (thread_id not in recent and len(recent) == thread_limit)
        ):
            continue
        recent.setdefault(thread_id, []).append(
            _RecentMessage(row["logical_event_id"], row["sender"], int(row["created_ts"])),
        )
    if not recent:
        return ()
    roots = {
        row["logical_event_id"]: _visible_message(row)
        for row in transaction.fetchall(
            _rows_by_id_sql(len(recent)),
            (principal_id, room_id, *recent, _ROOM_ACTIVITY_TITLE_BYTES),
        )
    }
    return tuple(
        ThreadActivity(
            thread_id=thread_id,
            recent=tuple(messages),
            root=roots.get(thread_id),
            summaries=_thread_summaries(
                transaction,
                principal_id,
                room_id=room_id,
                thread_id=thread_id,
                summary_tail=summary_tail,
                summary=summary,
            ),
        )
        for thread_id, messages in recent.items()
    )


def _page_rows(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    limit: int,
    before: ConversationCursor | None,
    exclude_event_types: tuple[str, ...],
) -> tuple[Row, ...]:
    """Return the order and stored size of one page's rows, newest first.

    A thread's root message carries no thread relation of its own — it becomes
    a root only when someone replies to it — so it is stored in the room
    conversation. Reading a thread therefore merges its replies with that one
    extra row, which is a primary-key lookup rather than a scan.
    """
    cursor_clause = "" if before is None else _CONVERSATION_CURSOR_CLAUSE
    cursor_params: tuple[object, ...] = () if before is None else (before.created_ts, before.logical_event_id)
    cursor_clause += _excluded_event_types_clause(exclude_event_types)
    cursor_params += exclude_event_types
    rows = list(
        transaction.fetchall(
            f"""
            SELECT {_PAGE_SIZE_COLUMNS} FROM visible_messages
            WHERE principal_id = ? AND room_id = ? AND thread_id = ?{cursor_clause}
            ORDER BY created_ts DESC, logical_event_id DESC
            LIMIT ?
            """,  # noqa: S608 - a fixed column list and a fixed clause, not input
            (principal_id, room_id, encode_thread_id(thread_id), *cursor_params, limit),
        ),
    )
    if thread_id is not None:
        root = transaction.fetchone(
            f"""
            SELECT {_PAGE_SIZE_COLUMNS} FROM visible_messages
            WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?{cursor_clause}
            """,  # noqa: S608 - a fixed column list and a fixed clause, not input
            (principal_id, room_id, thread_id, *cursor_params),
        )
        if root is not None and all(row["logical_event_id"] != thread_id for row in rows):
            rows.append(root)
            rows.sort(key=lambda row: (int(row["created_ts"]), row["logical_event_id"]), reverse=True)
            del rows[limit:]
    return tuple(rows)


def _load_rows(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    sized: tuple[Row, ...],
) -> tuple[Row, ...]:
    """Return the full rows a page was sized on, in the same order, by primary key."""
    if not sized:
        return ()
    placeholders = ", ".join("?" for _ in sized)
    loaded = {
        row["logical_event_id"]: row
        for row in transaction.fetchall(
            f"""
            SELECT {_PAGE_COLUMNS} FROM visible_messages
            WHERE principal_id = ? AND room_id = ? AND logical_event_id IN ({placeholders})
            """,  # noqa: S608 - a fixed column list and generated placeholders, not input
            (principal_id, room_id, *(row["logical_event_id"] for row in sized)),
        )
    }
    return tuple(loaded[row["logical_event_id"]] for row in sized)


def _rows_within_content_budget(rows: tuple[Row, ...]) -> int:
    """Return how many of one page's newest rows fit its content budget, never fewer than one.

    A row owing a refetch holds no content and costs nothing, so resolving it
    can only shorten the next read of the same page, never lengthen it.
    """
    total = 0
    for index, row in enumerate(rows):
        total += int(row["content_bytes"] or 0)
        if total > PAGE_CONTENT_BUDGET_BYTES:
            return max(index, 1)
    return len(rows)


def _rows_within_decoded_budget(rows: tuple[Row, ...]) -> int:
    """Return how many of one page's loaded rows fit what it may decode to, never fewer than one."""
    total = 0
    for index, row in enumerate(rows):
        content_json = row["content_json"] or ""
        total += (
            len(content_json)
            # Stored content is compact JSON: a structural object opens with an unescaped quote or closes at
            # once, and a structural separator is never followed by a space, so JSON text inside strings is free.
            + _DECODED_BYTES_PER_ARRAY * (content_json.count("[") - content_json.count('[\\"'))
            + _DECODED_BYTES_PER_OBJECT * (content_json.count('{"') + content_json.count("{}"))
            + _DECODED_BYTES_PER_SEPARATOR
            * (content_json.count(",") - content_json.count(", ") + content_json.count(":") - content_json.count(": "))
        )
        if total > _PAGE_DECODED_BUDGET_BYTES:
            return max(index, 1)
    return len(rows)


def later_message_exists(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    source_event_ids: tuple[str, ...],
    excluded_senders: frozenset[str],
    whole_room: bool = False,
) -> bool:
    """Return whether a non-poll message from someone outside ``excluded_senders`` came after these sources.

    A source no longer visible counts as nothing coming after it. With
    ``whole_room``, the room is one conversation, so a message in any of its
    threads counts.
    """
    placeholders = ", ".join("?" for _ in source_event_ids)
    excluded = ", ".join("?" for _ in excluded_senders) or "NULL"
    thread_clause = "" if whole_room else "AND later.thread_id = ?"
    thread_params = () if whole_room else (encode_thread_id(thread_id),)
    non_poll_clause = _excluded_event_types_clause(POLL_START_EVENT_TYPES)
    row = transaction.fetchone(
        f"""
        SELECT 1 AS present FROM visible_messages AS later
        WHERE later.principal_id = ? AND later.room_id = ? {thread_clause}
          AND later.logical_event_id NOT IN ({placeholders})
          AND later.sender NOT IN ({excluded}){non_poll_clause}
          AND later.created_ts > (
            SELECT MAX(source.created_ts) FROM visible_messages AS source
            WHERE source.principal_id = later.principal_id AND source.room_id = later.room_id
              AND source.logical_event_id IN ({placeholders})
          )
        LIMIT 1
        """,  # noqa: S608 - generated placeholders, values still bound
        (
            principal_id,
            room_id,
            *thread_params,
            *source_event_ids,
            *excluded_senders,
            *POLL_START_EVENT_TYPES,
            *source_event_ids,
        ),
    )
    return row is not None


def latest_visible_event_id(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str,
) -> str | None:
    """Return the newest visible event in one thread, or nothing if it is empty.

    The revision, not the logical message: the caller is building an
    ``m.in_reply_to`` fallback for clients that do not understand threads, and
    what those render is the event that is actually in the room.

    Unless that revision was redacted. A message keeps its row when the edit
    currently on screen is deleted -- the body is withheld pending a refetch,
    but the message did not stop existing -- and quoting a redacted event
    renders as nothing. Its logical event is the answer in that window: a
    redaction of the logical event deletes the whole row, so a row that is
    still here has an original that is still in the room.

    A withheld body is not enough to tell those apart. A message whose text
    lives in a sidecar is stored exactly the same way -- no body, refresh owed
    -- and its revision is a perfectly good event that was never redacted. Only
    the recorded redaction distinguishes them, so only it is consulted.
    """
    row = transaction.fetchone(
        """
        SELECT CASE
                   WHEN EXISTS (
                       SELECT 1 FROM event_redactions AS redaction
                       WHERE redaction.agent_name = ?
                         AND redaction.room_id = visible.room_id
                         AND redaction.event_id = visible.revision_event_id
                   )
                   THEN visible.logical_event_id
                   ELSE visible.revision_event_id
               END AS reply_target
        FROM visible_messages AS visible
        WHERE visible.principal_id = ? AND visible.room_id = ? AND visible.thread_id = ?
        ORDER BY visible.created_ts DESC, visible.logical_event_id DESC
        LIMIT 1
        """,
        (agent_of_principal(principal_id), principal_id, room_id, encode_thread_id(thread_id)),
    )
    return None if row is None else str(row["reply_target"])


def _walk_version(thread_id: str | None) -> int:
    """Return the walk version whose marker stands for one conversation."""
    return _ROOM_WALK_VERSION if thread_id is None else _THREAD_WALK_VERSION


def _current_hydration(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> Row | None:
    """Return this conversation's hydration row, if it still speaks for the room.

    A repairable recovery obligation withholds every marker in the room so the
    next read enters the repair path. A truncated obligation leaves its bounded
    context readable, but cannot certify completeness for copies. A marker an older walk
    version earned speaks for nothing, so the next read walks again.
    """
    row = transaction.fetchone(
        """
        SELECT hydration.membership_epoch AS hydrated_epoch,
               hydration.complete AS complete,
               hydration.attempted_policy_rank AS attempted_policy_rank,
               hydration.walk_version AS walk_version,
               COALESCE(membership.membership_epoch, 0) AS current_epoch,
               hydration.recovery_revision AS walk_revision,
               recovery.revision AS gap_revision,
               recovery.state AS recovery_state
        FROM conversation_hydration AS hydration
        LEFT JOIN room_membership AS membership
          ON membership.principal_id = hydration.principal_id
         AND membership.room_id = hydration.room_id
        LEFT JOIN room_history_recovery AS recovery
          ON recovery.principal_id = hydration.principal_id
         AND recovery.room_id = hydration.room_id
         AND recovery.state <> 'repaired'
        WHERE hydration.principal_id = ? AND hydration.room_id = ? AND hydration.thread_id = ?
        """,
        (principal_id, room_id, encode_thread_id(thread_id)),
    )
    if row is None or int(row["hydrated_epoch"]) != int(row["current_epoch"]):
        return None
    if int(row["walk_version"]) != _walk_version(thread_id):
        return None
    if row["recovery_state"] == "repairable":
        return None
    return row


def _needs_thread_walk(row: Row, thread_id: str | None) -> bool:
    """A truncated room walk cannot fill a gap in an older thread marker."""
    return thread_id is not None and row["gap_revision"] is not None and row["walk_revision"] != row["gap_revision"]


def _hydration_was_truncated(row: Row | None, thread_id: str | None) -> bool:
    if row is None:
        return False
    if not row["complete"]:
        return True
    return row["recovery_state"] is not None if thread_id is None else _needs_thread_walk(row, thread_id)


def conversation_is_hydrated(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> bool:
    """Return whether the prompt already has a walk under this membership and any outstanding gap."""
    row = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    return row is not None and not _needs_thread_walk(row, thread_id)


def conversation_is_complete(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> bool:
    """Return whether the walk that hydrated this conversation reached its end.

    Strictly stronger than being hydrated, and the two must not be confused. The
    hydration marker records that the one-time walk ran; this records that it
    ran out of conversation rather than out of allowance. A caller whose
    correctness is completeness rather than recency -- an export, not a prompt --
    asks this one, because a bounded walk leaves a warm marker over a partial
    conversation and nothing else distinguishes the two.

    A truncated recovery interval keeps this answer false even when its
    hydration marker would otherwise report a complete conversation.
    """
    row = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    return row is not None and bool(row["complete"]) and row["recovery_state"] is None


# A thread's hydration marker, and each of its rows' logical ID, visible revision, and refresh token.
type ThreadFingerprint = tuple[tuple[object, ...], frozenset[tuple[str, str, int | None]]]


def thread_fingerprint(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str,
) -> ThreadFingerprint | None:
    """Return what a strict read of one thread depends on, loading no content, or None while no marker stands.

    Every write to a visible message adds or removes its row, installs another revision, or sets or clears its refresh
    token, which a redaction sets to its own receipt order. Without a marker a strict read walks the server again.
    """
    marker = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    if marker is None:
        return None
    rows = transaction.fetchall(
        """
        SELECT logical_event_id, revision_event_id, refresh_token FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND thread_id = ?
        UNION ALL
        SELECT logical_event_id, revision_event_id, refresh_token FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
        """,
        (principal_id, room_id, encode_thread_id(thread_id), principal_id, room_id, thread_id),
    )
    return (
        tuple(marker[column] for column in ("hydrated_epoch", "complete", "attempted_policy_rank", "recovery_state")),
        frozenset((row["logical_event_id"], row["revision_event_id"], row["refresh_token"]) for row in rows),
    )


def conversation_hydration_coverage(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> HydrationCoverage | None:
    """Return what walks under this membership proved here, or nothing if none did.

    Everything a caller needs to decide whether walking again could change
    anything, and nothing else -- notably not history a skipped sync gap lost,
    which is what `conversation_is_complete` adds. That distinction is the
    difference between a reader deciding whether a conversation is whole and a
    hydrator deciding whether to walk it again, and conflating them made a
    lost-history room re-walk on every read to reach the same answer every
    time.

    Read as a whole record rather than as a predicate because the two facts in
    it answer to different owners. Whether a walk reached the start is a fact
    about the conversation; which policies have already been spent here only
    means something next to the caller's own policy, and only the caller knows
    that.

    Asked only by a caller that needs completeness. A prompt is served by the
    hydration marker alone, which is what keeps its warm reads free.
    """
    row = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    if row is None:
        return None
    return HydrationCoverage(
        reached_its_end=bool(row["complete"]) and row["recovery_state"] is None,
        attempted_policy_rank=int(row["attempted_policy_rank"]),
    )


def conversation_hydration_was_truncated(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> bool:
    """Return whether a walk ran for this conversation and stopped at a ceiling.

    The negation of `conversation_is_complete` is not this, and the difference
    decides whether a prompt is allowed to call its page whole. A conversation
    with no hydration row is not complete, but nothing is missing from it
    either -- there was never anything to walk. Only a row that ran and gave up
    proves the page is a suffix.

    So an export, whose correctness is completeness, asks
    `conversation_is_complete` and refuses anything less. A prompt, whose
    correctness is recency, asks this and accepts everything except a proven
    truncation.

    A room gap leaves a suffix unless a thread walk after that gap read the
    entire thread independently. That proves nothing about the room timeline.
    """
    row = _current_hydration(transaction, principal_id, room_id=room_id, thread_id=thread_id)
    return _hydration_was_truncated(row, thread_id)


def mark_conversation_hydrated(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    complete: bool,
    attempted_policy_rank: int,
    expected_membership_epoch: int,
    expected_projection_generation: int,
    recovery_revision: int | None,
) -> bool:
    """Publish a completed hydration unless membership or the gap moved under it.

    Projection chunks remain untrusted until this final marker commits. Each
    chunk claims the same epoch before writing, and this transaction claims it
    once more before publishing coverage, so a fence between any two commits
    deletes the earlier rows and makes every later step refuse the stale epoch.

    Coverage only grows within one membership epoch, walk version and gap. Two
    hydrators can finish in either order, and a narrower walk finishing last
    cannot overwrite the wider walk's proof that it reached the end or
    attempted a stronger policy. A later membership is a different view and
    clears both facts, and so does a newer walk version, because an older
    walk's proof is the thing that version stopped trusting.
    """
    if not claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=expected_membership_epoch,
        expected_projection_generation=expected_projection_generation,
    ):
        return False
    if thread_id is not None:
        # Recording a new gap takes the same membership lock. An earlier walk
        # finishing late must not replace a marker earned after that gap.
        gap = transaction.fetchone(
            "SELECT revision FROM room_history_recovery WHERE principal_id = ? AND room_id = ? AND state <> 'repaired'",
            (principal_id, room_id),
        )
        if (gap["revision"] if gap is not None else None) != recovery_revision:
            return False
    publish_conversation_hydration(
        transaction,
        principal_id,
        room_id=room_id,
        thread_id=thread_id,
        complete=complete,
        attempted_policy_rank=attempted_policy_rank,
        membership_epoch=expected_membership_epoch,
        recovery_revision=recovery_revision,
    )
    return True


def publish_conversation_hydration(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    complete: bool,
    attempted_policy_rank: int,
    membership_epoch: int,
    recovery_revision: int | None = None,
) -> None:
    """Publish hydration after the caller has claimed ``membership_epoch``."""
    transaction.execute(
        """
        INSERT INTO conversation_hydration (
            principal_id, room_id, thread_id, membership_epoch, complete, attempted_policy_rank, walk_version,
            recovery_revision
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, room_id, thread_id) DO UPDATE SET
            membership_epoch = excluded.membership_epoch,
            complete = CASE
                WHEN conversation_hydration.membership_epoch = excluded.membership_epoch
                     AND conversation_hydration.walk_version = excluded.walk_version
                     AND (excluded.recovery_revision IS NULL
                          OR conversation_hydration.recovery_revision = excluded.recovery_revision)
                     AND conversation_hydration.complete <> 0
                THEN conversation_hydration.complete
                ELSE excluded.complete
            END,
            attempted_policy_rank = CASE
                WHEN conversation_hydration.membership_epoch = excluded.membership_epoch
                     AND conversation_hydration.walk_version = excluded.walk_version
                     AND (excluded.recovery_revision IS NULL
                          OR conversation_hydration.recovery_revision = excluded.recovery_revision)
                     AND conversation_hydration.attempted_policy_rank > excluded.attempted_policy_rank
                THEN conversation_hydration.attempted_policy_rank
                ELSE excluded.attempted_policy_rank
            END,
            walk_version = excluded.walk_version,
            recovery_revision = excluded.recovery_revision
        """,
        (
            principal_id,
            room_id,
            encode_thread_id(thread_id),
            membership_epoch,
            int(complete),
            attempted_policy_rank,
            _walk_version(thread_id),
            recovery_revision,
        ),
    )


def revoke_room_hydration(transaction: Transaction, principal_id: str, *, room_id: str) -> None:
    """Drop every conversation marker in one room so each is walked again on its next read."""
    transaction.execute(
        "DELETE FROM conversation_hydration WHERE principal_id = ? AND room_id = ?",
        (principal_id, room_id),
    )


def _visible_message(row: Row) -> VisibleMessage:
    content = decode_content(row["content_json"])
    if row["event_type"] == "m.room.message" and has_agent_username(row["sender"]):
        # A row stored by the release before tool markers left the text holds an upgraded agent's reply without them.
        content = tool_markers_in_text(content)
    return VisibleMessage(
        logical_event_id=row["logical_event_id"],
        room_id=row["room_id"],
        thread_id=decode_thread_id(row["thread_id"]),
        sender=row["sender"],
        created_ts=int(row["created_ts"]),
        revision_event_id=row["revision_event_id"],
        revision_ts=int(row["revision_ts"]),
        content=content,
        event_type=row["event_type"],
    )


def _refresh_request(transaction: Transaction, principal_id: str, row: Row) -> RefreshRequest:
    return RefreshRequest(
        room_id=row["room_id"],
        thread_id=decode_thread_id(row["thread_id"]),
        logical_event_id=row["logical_event_id"],
        revision_event_id=row["revision_event_id"],
        refresh_token=int(row["refresh_token"]),
        membership_epoch=int(row["membership_epoch"]),
        projection_generation=projection_generation(transaction, principal_id, row["room_id"]),
    )
