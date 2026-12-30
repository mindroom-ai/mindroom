"""The SQLite store of calls between people, their lines, Pause, and their apps' check-ins.

A call's lines are kept only until its transcript message is posted; after that the call keeps only what stops the
message, or an edit of its row, being posted twice, until it is forgotten. Times are seconds since the epoch. Every
method is one short transaction, so callers on the event loop run it in a thread.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from mindroom.call_transcripts.segments import MAX_REMOTE_SPEAKER, SpeechResult, validated_segments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path
    from threading import Event

    from mindroom.call_transcripts.segments import SpeechSegment

__all__ = ["CallSource", "CallTranscriptStore", "RowEdit", "SpeakerRole", "StoredCall", "StoredLine", "database_path"]

type CallSource = Literal["native", "external"]
type SpeakerRole = Literal["self", "remote"]

type _LineKind = Literal["speech", "gap"]
type _GapReason = Literal["paused", "not-transcribed"]
# The last edit made to an ended call's row: "ended" gives the end, "transcript" also links the transcript message.
type RowEdit = Literal["ended", "transcript"]

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS calls (
        id TEXT PRIMARY KEY,
        room_id TEXT NOT NULL,
        started_at REAL NOT NULL,
        ended_at REAL,
        row_event_id TEXT,
        retry_at REAL,
        notes_failures INTEGER NOT NULL DEFAULT 0,
        transcript_done_at REAL,
        transcript_event_id TEXT,
        row_edit TEXT,
        paused_since REAL,
        paused_by TEXT
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS calls_one_live_call_per_room ON calls(room_id) WHERE ended_at IS NULL",
    """
    CREATE TABLE IF NOT EXISTS lines (
        id TEXT PRIMARY KEY,
        call_id TEXT NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        said_at REAL NOT NULL,
        seconds REAL NOT NULL,
        kind TEXT NOT NULL,
        text TEXT,
        reason TEXT,
        CHECK (
            (kind = 'speech' AND text IS NOT NULL AND reason IS NULL)
            OR (kind = 'gap' AND text IS NULL AND reason IN ('paused', 'not-transcribed'))
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS lines_by_call ON lines(call_id, said_at)",
    """
    CREATE TABLE IF NOT EXISTS presence (
        call_id TEXT NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        present_at REAL NOT NULL,
        has_left INTEGER NOT NULL,
        PRIMARY KEY (call_id, user_id)
    )
    """,
)


@dataclass(frozen=True, slots=True)
class StoredCall:
    """One call in a room, from its start until it is forgotten after its transcript message."""

    id: str
    room_id: str
    started_at: float
    ended_at: float | None
    """None while the call is live."""
    row_event_id: str | None
    """The event ID of the notice the room's poster posts for the call; None until it is up."""
    retry_at: float | None
    """When the call's Matrix writes may be tried again after one failed; None until one fails."""
    notes_failures: int
    """How many times the call's notes have failed."""
    transcript_done_at: float | None
    """When the transcript message was posted, or found to have nothing to post; its lines are gone from then on."""
    transcript_event_id: str | None
    """The posted transcript message, None until it is posted or when there was nothing to post."""
    row_edit: RowEdit | None
    """The last edit made to the row; None before any."""
    paused_since: float | None
    """When the current pause began, None while transcription is not paused."""
    paused_by: str | None
    """Who paused, None while transcription is not paused."""
    source_kind: CallSource = "native"
    app_name: str | None = None
    owner_user_id: str | None = None
    private_assistant_user_id: str | None = None
    """The assistant pinned with ``owner_user_id`` at personal admission; None for native or shared calls."""
    privacy_revoked: bool = False


@dataclass(frozen=True, slots=True)
class StoredLine:
    """One stretch of speech, or one gap, in a call's transcript."""

    id: str
    call_id: str
    user_id: str
    said_at: float
    seconds: float
    kind: _LineKind
    text: str | None
    """What was said, for speech."""
    reason: _GapReason | None
    """Why nothing was transcribed, for a gap."""
    speaker_role: SpeakerRole = "self"
    remote_speaker: int | None = None


@dataclass(frozen=True, slots=True)
class _AppPresence:
    """When one person's app last checked in to a call, and whether it left then."""

    present_at: float
    left: bool


class _SpeechBatchRefusedError(Exception):
    """The call no longer accepts lines; roll back the full upload."""


class CallTranscriptStore:
    """Calls, their lines and their apps' check-ins in ``<storage_root>/call_transcripts/calls.db``."""

    def __init__(self, storage_root: Path) -> None:
        self.path = database_path(storage_root)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path.parent.chmod(0o700)
        with self._transaction() as connection:
            for statement in _SCHEMA:
                connection.execute(statement)
            _add_capture_columns(connection)
        self.path.chmod(0o600)

    def ensure_live_call(
        self,
        room_id: str,
        *,
        at: float,
        source_kind: CallSource = "native",
        app_name: str | None = None,
        owner_user_id: str | None = None,
        private_assistant_user_id: str | None = None,
    ) -> tuple[StoredCall, bool]:
        """Return the room's live call, starting one at ``at`` if there is none, and whether it started now."""
        with self._transaction() as connection:
            live = _live_call(connection, room_id)
            if live is not None:
                return live, False
            call = StoredCall(
                id=uuid.uuid4().hex,
                room_id=room_id,
                started_at=at,
                ended_at=None,
                row_event_id=None,
                retry_at=None,
                notes_failures=0,
                transcript_done_at=None,
                transcript_event_id=None,
                row_edit=None,
                paused_since=None,
                paused_by=None,
                source_kind=source_kind,
                app_name=app_name,
                owner_user_id=owner_user_id,
                private_assistant_user_id=private_assistant_user_id,
            )
            connection.execute(
                "INSERT INTO calls (id, room_id, started_at, source_kind, app_name, owner_user_id, private_assistant_user_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (call.id, room_id, at, source_kind, app_name, owner_user_id, private_assistant_user_id),
            )
            return call, True

    def live_call(self, room_id: str) -> StoredCall | None:
        """Return the room's live call, if any."""
        with closing(self._connect()) as connection:
            return _live_call(connection, room_id)

    def calls(self) -> list[StoredCall]:
        """Return every call, live or ended, that is not forgotten, oldest first."""
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM calls ORDER BY started_at").fetchall()
        return [_call(row) for row in rows]

    def call(self, call_id: str) -> StoredCall | None:
        """Return one call, live or ended, unless it was forgotten."""
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        return None if row is None else _call(row)

    def end_call(self, call_id: str, *, at: float) -> bool:
        """End a live call and its pause at ``at``; False if it is not live."""
        with self._transaction() as connection:
            _end_pause(connection, call_id, at=at)
            return (
                connection.execute(
                    "UPDATE calls SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                    (at, call_id),
                ).rowcount
                == 1
            )

    def set_row_event_id(self, call_id: str, event_id: str) -> None:
        """Record the event ID of the call's posted row."""
        self._write("UPDATE calls SET row_event_id = ? WHERE id = ?", (event_id, call_id))

    def postpone(self, call_id: str, *, until: float) -> None:
        """Hold the call's Matrix writes until ``until``."""
        self._write("UPDATE calls SET retry_at = ? WHERE id = ?", (until, call_id))

    def count_failed_notes(self, call_id: str) -> None:
        """Count a failed attempt at the call's notes."""
        self._write("UPDATE calls SET notes_failures = notes_failures + 1 WHERE id = ?", (call_id,))

    def finish_transcript(
        self,
        call_id: str,
        *,
        at: float,
        event_id: str | None = None,
        revoke_privacy: bool = False,
    ) -> float | None:
        """Mark an ended call's transcript done at ``at``, with a link to ``event_id`` if any, and delete its lines.

        Returns the seconds people spoke in the call, by its lines but its pauses, or None if not pending.
        Revocation ends capture and suppresses pending Matrix writes, even after transcript completion.
        """
        with self._transaction() as connection:
            if revoke_privacy:
                connection.execute(
                    "UPDATE calls SET privacy_revoked = 1, ended_at = coalesce(ended_at, ?),"
                    " paused_since = NULL, paused_by = NULL WHERE id = ?",
                    (at, call_id),
                )
            if not connection.execute(
                "UPDATE calls SET transcript_done_at = ?, transcript_event_id = ?"
                " WHERE id = ? AND ended_at IS NOT NULL AND transcript_done_at IS NULL",
                (at, event_id, call_id),
            ).rowcount:
                return None
            (speech_seconds,) = connection.execute(
                "SELECT coalesce(sum(seconds), 0.0) FROM lines WHERE call_id = ? AND reason IS NOT 'paused'",
                (call_id,),
            ).fetchone()
            connection.execute("DELETE FROM lines WHERE call_id = ?", (call_id,))
            return speech_seconds

    def record_row_edit(self, call_id: str, edit: RowEdit) -> None:
        """Record the row's latest edit; an ``ended`` edit never overwrites a ``transcript`` one."""
        self._write(
            "UPDATE calls SET row_edit = ? WHERE id = ? AND (row_edit IS NULL OR ? = 'transcript')",
            (edit, call_id, edit),
        )

    def forget_finished_calls(self, *, before: float, ended_before: float) -> int:
        """Forget the calls whose transcript message was done before ``before``; return how many.

        A call whose row is still to be posted or edited is kept until it is, unless it ended before ``ended_before``.
        """
        with closing(self._connect()) as connection:
            return connection.execute(
                "DELETE FROM calls WHERE transcript_done_at < ? AND (ended_at < ? OR privacy_revoked"
                " OR row_edit = 'transcript' OR (row_edit = 'ended' AND transcript_event_id IS NULL))",
                (before, ended_before),
            ).rowcount

    def add_speech(
        self,
        call_id: str,
        *,
        user_id: str,
        said_at: float,
        seconds: float,
        text: str,
        speaker_role: SpeakerRole = "self",
    ) -> StoredLine | None:
        """Add what ``user_id`` said, unless the call's transcript message is done or the call is gone."""
        return self._add_line(
            StoredLine(
                id=uuid.uuid4().hex,
                call_id=call_id,
                user_id=user_id,
                said_at=said_at,
                seconds=seconds,
                kind="speech",
                text=text,
                reason=None,
                speaker_role=speaker_role,
            ),
        )

    def add_remote_segments(
        self,
        call_id: str,
        *,
        user_id: str,
        said_at: float,
        segments: Sequence[SpeechSegment],
    ) -> StoredLine | None:
        """Write one upload's validated remote segments together, returning the first persisted line."""
        lines = [
            StoredLine(
                id=uuid.uuid4().hex,
                call_id=call_id,
                user_id=user_id,
                said_at=start,
                seconds=seconds,
                kind="speech",
                text=segment.text,
                reason=None,
                speaker_role="remote",
                remote_speaker=segment.remote_speaker,
            )
            for segment in segments
            for start, seconds in [_time_remote_segment(said_at, segment)]
        ]
        with suppress(_SpeechBatchRefusedError), self._transaction() as connection:
            for line in lines:
                if not _insert_line(connection, line):
                    raise _SpeechBatchRefusedError
            return lines[0] if lines else None
        return None

    def replace_remote_speech(
        self,
        call_id: str,
        *,
        ended_at: float,
        originals: Sequence[StoredLine],
        splits: Mapping[str, tuple[SpeechSegment, ...]],
        deadline: float,
        retired: Event,
    ) -> list[StoredLine] | None:
        """Apply only validated splits to an unchanged, ended external transcript before its first send."""

        def aborted() -> bool:
            return retired.is_set() or time.monotonic() >= deadline

        if aborted():
            return None
        with suppress(_SpeechBatchRefusedError), self._transaction(timeout=0, abort=aborted) as connection:
            call = connection.execute(
                "SELECT 1 FROM calls WHERE id = ? AND source_kind = 'external' AND ended_at = ?"
                " AND transcript_done_at IS NULL AND NOT privacy_revoked",
                (call_id, ended_at),
            ).fetchone()
            lines = _ordered_lines(connection, call_id)
            if call is None:
                return None
            if lines != list(originals):
                return lines
            remote = {line.id: line for line in lines if line.kind == "speech" and line.speaker_role == "remote"}
            if not splits.keys() <= remote.keys() or any(line.remote_speaker is not None for line in remote.values()):
                return None
            # The chronological tie-break must survive restart: expand each original in place in row order.
            updated = _expand_remote_splits(lines, splits, abort=aborted)
            connection.execute("DELETE FROM lines WHERE call_id = ?", (call_id,))
            for line in updated:
                if not _insert_line(connection, line):
                    raise _SpeechBatchRefusedError
            return updated
        return None

    def add_gap(
        self,
        call_id: str,
        *,
        user_id: str,
        said_at: float,
        seconds: float,
        reason: _GapReason,
        speaker_role: SpeakerRole = "self",
    ) -> StoredLine | None:
        """Add a stretch nothing was transcribed for, unless the call's transcript message is done or it is gone."""
        return self._add_line(
            StoredLine(
                id=uuid.uuid4().hex,
                call_id=call_id,
                user_id=user_id,
                said_at=said_at,
                seconds=seconds,
                kind="gap",
                text=None,
                reason=reason,
                speaker_role=speaker_role,
            ),
        )

    def set_pause(self, call_id: str, paused_by: str | None, *, at: float) -> None:
        """Pause a live call from ``at`` as ``paused_by`` unless it is paused, or with None resume it at ``at``.

        Resuming adds the pause's one ``paused`` gap, from when it began under the person who began it.
        """
        with self._transaction() as connection:
            if paused_by is None:
                _end_pause(connection, call_id, at=at)
            else:
                connection.execute(
                    "UPDATE calls SET paused_since = ?, paused_by = ?"
                    " WHERE id = ? AND ended_at IS NULL AND paused_since IS NULL",
                    (at, paused_by, call_id),
                )

    def overlaps_pause(self, call_id: str, *, start: float, end: float) -> bool:
        """Return whether a stretch said from ``start`` to ``end`` overlaps one of the call's ended pauses."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM lines WHERE call_id = ? AND kind = 'gap' AND reason = 'paused'"
                " AND said_at < ? AND said_at + seconds > ?",
                (call_id, end, start),
            ).fetchone()
        return row is not None

    def lines(self, call_id: str, *, after: str | None = None) -> list[StoredLine]:
        """Return the call's lines in the order they were added: all, or those added after the line ``after``.

        A line ``after`` that is not one of the call's counts as none, so all are returned.
        """
        with closing(self._connect()) as connection:
            return _ordered_lines(connection, call_id, after=after)

    def record_presence(self, call_id: str, user_id: str, *, at: float, left: bool = False) -> None:
        """Record that ``user_id``'s app checked in to the call at ``at``, and whether it left then.

        A record older than the one kept changes nothing, so an overtaken request cannot undo a later one.
        """
        self._write(
            "INSERT INTO presence (call_id, user_id, present_at, has_left) VALUES (?, ?, ?, ?)"
            " ON CONFLICT (call_id, user_id) DO UPDATE"
            " SET present_at = excluded.present_at, has_left = excluded.has_left"
            " WHERE excluded.present_at >= presence.present_at",
            (call_id, user_id, at, left),
        )

    def presence(self, call_id: str) -> dict[str, _AppPresence]:
        """Return when each person's app last checked in to the call, by user ID, for everyone whose app was in it."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT user_id, present_at, has_left FROM presence WHERE call_id = ?",
                (call_id,),
            ).fetchall()
        return {row["user_id"]: _AppPresence(present_at=row["present_at"], left=bool(row["has_left"])) for row in rows}

    def _add_line(self, line: StoredLine) -> StoredLine | None:
        with closing(self._connect()) as connection:
            return line if _insert_line(connection, line) else None

    def _write(self, statement: str, parameters: tuple[object, ...]) -> None:
        """Run one statement as its own transaction."""
        with closing(self._connect()) as connection:
            connection.execute(statement, parameters)

    @contextmanager
    def _transaction(
        self,
        *,
        timeout: float = 10,
        abort: Callable[[], bool] | None = None,
    ) -> Iterator[sqlite3.Connection]:
        """Run the block as one write transaction, committing when it exits normally."""
        with closing(self._connect(timeout=timeout)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if abort is not None:
                    connection.set_progress_handler(abort, 1000)
                try:
                    yield connection
                finally:
                    if abort is not None:
                        connection.set_progress_handler(None, 0)
                # The last check is the commit decision; nothing can interrupt COMMIT once accepted.
                if abort is not None and abort():
                    raise _SpeechBatchRefusedError  # noqa: TRY301 - the veto rolls back like any write failure
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def _connect(self, *, timeout: float = 10) -> sqlite3.Connection:
        # Do not enable WAL: runtime storage may use network filesystems or single-file backups.
        connection = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection


def database_path(storage_root: Path) -> Path:
    """Return where the call database is under the storage root, made by the first store opened there."""
    return storage_root / "call_transcripts" / "calls.db"


# LEGACY_COMPAT: Call databases without capture metadata.
# Legacy format: calls and lines lacked capture provenance, private consent, and speaker role columns.
# Last legacy release: v2026.12.526 at review; external capture is not yet released.
# Handling: add columns at store startup; existing rows remain native, with self speech.
# Coverage: tests/call_transcripts/test_store.py::test_opening_an_old_database_preserves_native_calls
# LEGACY_COMPAT: Call databases without anonymous speaker labels.
# Legacy format: capture-aware lines had a speaker role but no label column.
# Last legacy release: v2026.12.533 at review; the optional label replaces no existing field.
# Handling: add the nullable column at startup without changing old rows or their attribution.
# Coverage: tests/call_transcripts/test_store.py::test_opening_an_old_database_preserves_external_calls
def _add_capture_columns(connection: sqlite3.Connection) -> None:
    additions = {
        "calls": {
            "source_kind": "TEXT NOT NULL DEFAULT 'native'",
            "app_name": "TEXT",
            "owner_user_id": "TEXT",
            "private_assistant_user_id": "TEXT",
            "privacy_revoked": "INTEGER NOT NULL DEFAULT 0",
        },
        "lines": {
            "speaker_role": "TEXT NOT NULL DEFAULT 'self' CHECK (speaker_role IN ('self', 'remote'))",
            "remote_speaker": (
                "INTEGER CHECK (remote_speaker IS NULL OR (typeof(remote_speaker) = 'integer'"
                f" AND remote_speaker BETWEEN 1 AND {MAX_REMOTE_SPEAKER} AND speaker_role = 'remote' AND kind = 'speech'))"
            ),
        },
    }
    for table, columns in additions.items():
        existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        for column, definition in columns.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _end_pause(connection: sqlite3.Connection, call_id: str, *, at: float) -> None:
    """End the call's pause at ``at``, if it is paused, adding its one ``paused`` gap under the person who began it."""
    pause = connection.execute(
        "SELECT paused_since, paused_by FROM calls WHERE id = ? AND paused_since IS NOT NULL",
        (call_id,),
    ).fetchone()
    if pause is None:
        return
    connection.execute("UPDATE calls SET paused_since = NULL, paused_by = NULL WHERE id = ?", (call_id,))
    _insert_line(
        connection,
        StoredLine(
            id=uuid.uuid4().hex,
            call_id=call_id,
            user_id=pause["paused_by"],
            said_at=pause["paused_since"],
            seconds=max(0.0, at - pause["paused_since"]),
            kind="gap",
            text=None,
            reason="paused",
        ),
    )


def _time_remote_segment(said_at: float, segment: SpeechSegment) -> tuple[float, float]:
    return said_at + segment.start_ms / 1000, (segment.end_ms - segment.start_ms) / 1000


def _expand_remote_splits(
    lines: Sequence[StoredLine],
    splits: Mapping[str, tuple[SpeechSegment, ...]],
    *,
    abort: Callable[[], bool],
) -> list[StoredLine]:
    ordered = sorted(lines, key=lambda line: line.said_at)
    updated = []
    for index, line in enumerate(ordered):
        if (segments := splits.get(line.id)) is None:
            updated.append(line)
            continue
        assert line.text is not None
        validated = validated_segments(SpeechResult(line.text, segments), seconds=line.seconds, allow_untimed=True)
        if abort() or not validated or " ".join(s.text for s in validated) != line.text:
            raise _SpeechBatchRefusedError
        if index + 1 < len(ordered) and line.said_at + validated[-1].start_ms / 1000 > ordered[index + 1].said_at:
            updated.append(line)  # A split must not insert a later upload between this upload's words.
            continue
        updated.extend(
            replace(
                line,
                id=uuid.uuid4().hex if part else line.id,
                said_at=start,
                seconds=seconds,
                text=segment.text,
                remote_speaker=segment.remote_speaker,
            )
            for part, segment in enumerate(validated)
            for start, seconds in [_time_remote_segment(line.said_at, segment)]
        )
    return updated


def _ordered_lines(connection: sqlite3.Connection, call_id: str, *, after: str | None = None) -> list[StoredLine]:
    return [
        _line(row)
        for row in connection.execute(
            "SELECT * FROM lines WHERE call_id = ?"
            " AND rowid > coalesce((SELECT rowid FROM lines WHERE id = ? AND call_id = ?), 0) ORDER BY rowid",
            (call_id, after, call_id),
        )
    ]


def _insert_line(connection: sqlite3.Connection, line: StoredLine) -> bool:
    """Add a line to a pending call, allowing labels only for external calls; return whether it was added."""
    return (
        connection.execute(
            "INSERT INTO lines (id, call_id, user_id, said_at, seconds, kind, text, reason, speaker_role, remote_speaker)"
            " SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"
            " WHERE EXISTS (SELECT 1 FROM calls WHERE id = ? AND transcript_done_at IS NULL"
            " AND (source_kind = 'external' OR ? IS NULL))",
            (
                line.id,
                line.call_id,
                line.user_id,
                line.said_at,
                line.seconds,
                line.kind,
                line.text,
                line.reason,
                line.speaker_role,
                line.remote_speaker,
                line.call_id,
                line.remote_speaker,
            ),
        ).rowcount
        > 0
    )


def _live_call(connection: sqlite3.Connection, room_id: str) -> StoredCall | None:
    row = connection.execute("SELECT * FROM calls WHERE room_id = ? AND ended_at IS NULL", (room_id,)).fetchone()
    return None if row is None else _call(row)


def _call(row: sqlite3.Row) -> StoredCall:
    return StoredCall(
        id=row["id"],
        room_id=row["room_id"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        row_event_id=row["row_event_id"],
        retry_at=row["retry_at"],
        notes_failures=row["notes_failures"],
        transcript_done_at=row["transcript_done_at"],
        transcript_event_id=row["transcript_event_id"],
        row_edit=cast("RowEdit | None", row["row_edit"]),
        paused_since=row["paused_since"],
        paused_by=row["paused_by"],
        source_kind=cast("CallSource", row["source_kind"]),
        app_name=row["app_name"],
        owner_user_id=row["owner_user_id"],
        private_assistant_user_id=row["private_assistant_user_id"],
        privacy_revoked=bool(row["privacy_revoked"]),
    )


def _line(row: sqlite3.Row) -> StoredLine:
    return StoredLine(
        id=row["id"],
        call_id=row["call_id"],
        user_id=row["user_id"],
        said_at=row["said_at"],
        seconds=row["seconds"],
        kind=cast("_LineKind", row["kind"]),
        text=row["text"],
        reason=cast("_GapReason | None", row["reason"]),
        speaker_role=cast("SpeakerRole", row["speaker_role"]),
        remote_speaker=row["remote_speaker"],
    )
