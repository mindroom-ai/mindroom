"""Owner-scoped SQLite operations; call off the event loop."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import fields, replace
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.sharing.models import (
    DAY,
    DEDUP_SECONDS,
    LEASE_SECONDS,
    MAX_ITEMS,
    MAX_RULES,
    ConflictError,
    DeliveryIntent,
    DeliveryMode,
    ItemPatch,
    NotFoundError,
    PossibleDuplicateError,
    QuotaExceededError,
    ShareItem,
    ShareStatus,
    SharingRule,
    SourceKind,
    SourceMatch,
)
from mindroom.sqlite_utils import begun, ensure_delete_journal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.sharing.models import ItemCreate, ShareRequest

__all__ = ["ShareStore"]


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS share_items (
        item_id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL,
        title TEXT NOT NULL, content_markdown TEXT NOT NULL, source_kind TEXT NOT NULL,
        source_room_id TEXT, source_ref TEXT, source_encrypted INTEGER NOT NULL,
        status TEXT NOT NULL, downgrade_reason TEXT,
        created_at REAL NOT NULL, updated_at REAL NOT NULL, expires_at REAL NOT NULL,
        target_room_id TEXT, target_thread_id TEXT, shared_event_id TEXT, revision INTEGER NOT NULL DEFAULT 0,
        delivery_txn_id TEXT, delivery_sender_id TEXT, delivery_device_id TEXT,
        delivery_wire_event_type TEXT, delivery_frozen_payload_json TEXT, delivery_started_at REAL, claimed_at REAL
    )""",
    "CREATE INDEX IF NOT EXISTS items_owner_cursor ON share_items(owner_user_id, item_id)",
    "CREATE INDEX IF NOT EXISTS items_owner_status ON share_items(owner_user_id, status, expires_at)",
    """CREATE TABLE IF NOT EXISTS sharing_rules (
        rule_id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, name TEXT NOT NULL,
        source_kind TEXT NOT NULL, source_match TEXT NOT NULL, target_room_id TEXT NOT NULL, target_thread_id TEXT,
        delivery_mode TEXT NOT NULL, enabled INTEGER NOT NULL, consent_granted_at REAL,
        allow_encryption_downgrade INTEGER NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS rules_owner_cursor ON sharing_rules(owner_user_id, rule_id)",
)
_PIN_COLUMNS = tuple(field.name for field in fields(DeliveryIntent))
_EDIT_CONFLICT = "Only an unexpired, unclaimed pending item can be edited."
_MAX_LIST_CONTENT_BYTES = 512 * 1024


def _item(row: sqlite3.Row) -> ShareItem:
    data = dict(row)
    intent = {key: data.pop(key) for key in _PIN_COLUMNS}
    data.update(
        status=ShareStatus(row["status"]),
        source_kind=SourceKind(row["source_kind"]),
        source_encrypted=bool(row["source_encrypted"]),
        intent=None if row["delivery_txn_id"] is None else DeliveryIntent(**intent),
        revision=row["revision"] + 1,  # Expose one-based revisions without rewriting stored counters.
    )
    return ShareItem(**data)


def _rule(row: sqlite3.Row) -> SharingRule:
    data = dict(row)
    data.update(
        source_kind=SourceKind(row["source_kind"]),
        source_match=SourceMatch.model_validate_json(row["source_match"]),
        delivery_mode=DeliveryMode(row["delivery_mode"]),
        enabled=bool(row["enabled"]),
        allow_encryption_downgrade=bool(row["allow_encryption_downgrade"]),
    )
    return SharingRule(**data)


def _expired_intent(item: ShareItem, now: float) -> bool:
    pin = item.intent
    return (
        item.status == ShareStatus.SENDING
        and pin is not None
        and now >= max(pin.claimed_at + LEASE_SECONDS, pin.delivery_started_at + DEDUP_SECONDS)
    )


def _visible_item(item: ShareItem, now: float) -> ShareItem:
    if _expired_intent(item, now):
        # Project the same revision that delivery_item will persist for the failed send.
        return replace(item, status=ShareStatus.FAILED, revision=item.revision + 1)
    return item


def _retention_expired(now: float) -> tuple[str, tuple[float, float, float]]:
    return (
        """((status NOT IN ('shared', 'dismissed') AND expires_at <= ?
            AND (status != 'sending' OR claimed_at IS NULL OR claimed_at <= ?))
            OR (status IN ('shared', 'dismissed') AND updated_at <= ?))""",
        (now - DAY, now - DEDUP_SECONDS, now - 30 * DAY),
    )


class ShareStore:
    """The queue and rules for one canonical owner and their permitted aliases."""

    def __init__(self, storage_root: Path, owner: str, aliases: set[str]) -> None:
        """Bind record lookups to the caller's identity set; inserts use the canonical ID."""
        self.path = storage_root / "sharing" / "sharing.db"
        self.owner = owner
        self.aliases = tuple(sorted(aliases | {owner}))
        self._scope = f"owner_user_id IN ({', '.join('?' for _ in self.aliases)})"

    @contextmanager
    def _transaction(self, *, write: bool = False, keep: str = "") -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.path.parent.chmod(0o700)
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=True)
        self.path.chmod(0o600)
        # DELETE mode keeps network filesystems and single-file backups safe.
        with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            ensure_delete_journal(conn)
            for statement in _SCHEMA:
                conn.execute(statement)
            with begun(conn, write=write):
                yield conn
                if write:
                    self._cleanup(conn, keep)

    def _cleanup(self, conn: sqlite3.Connection, keep: str) -> None:
        expired, cutoffs = _retention_expired(time.time())
        conn.execute(
            f"""DELETE FROM share_items WHERE item_id IN (
                SELECT item_id FROM share_items WHERE item_id != ? AND {expired}
                ORDER BY expires_at, item_id LIMIT 100
            )""",  # noqa: S608 - fixed retention predicate
            (keep, *cutoffs),
        )
        # The current operation's item, if terminal, counts toward the cap but cannot be pruned.
        conn.execute(
            f"""DELETE FROM share_items WHERE item_id IN (
                SELECT item_id FROM share_items WHERE {self._scope} AND status IN ('shared', 'dismissed')
                ORDER BY (item_id = ?) DESC, updated_at DESC, item_id DESC LIMIT -1 OFFSET ?
            )""",  # noqa: S608 - scope substitutes placeholders only
            (*self.aliases, keep, MAX_ITEMS),
        )

    def _get_item(self, conn: sqlite3.Connection, item_id: str, *, include_expired: bool = False) -> ShareItem:
        retention = ""
        cutoffs: tuple[float, ...] = ()
        if not include_expired:
            expired, cutoffs = _retention_expired(time.time())
            retention = f" AND NOT {expired}"
        row = conn.execute(
            f"SELECT * FROM share_items WHERE {self._scope} AND item_id = ?{retention}",  # noqa: S608
            (*self.aliases, item_id, *cutoffs),
        ).fetchone()
        if row is None:
            msg = "Share item not found."
            raise NotFoundError(msg)
        return _item(row)

    def _update(self, conn: sqlite3.Connection, item: ShareItem, **changes: object) -> ShareItem:
        # Only fixed internal column names or validated patch fields reach this helper.
        assignments = ", ".join(f"{key} = ?" for key in changes)
        row = conn.execute(
            f"UPDATE share_items SET {assignments}, revision = revision + 1, updated_at = ?"  # noqa: S608
            f" WHERE {self._scope} AND item_id = ? RETURNING *",
            (*changes.values(), time.time(), *self.aliases, item.item_id),
        ).fetchone()
        return _item(row)

    def _check_capacity(self, conn: sqlite3.Connection, now: float) -> None:
        # Unconfirmed sends reserve a slot so a definitive refusal can return to the queue.
        count = conn.execute(
            f"SELECT count(*) FROM share_items WHERE {self._scope} AND expires_at > ?"  # noqa: S608
            " AND (status = 'pending' OR (status = 'sending' AND MAX(claimed_at + ?, delivery_started_at + ?) > ?))",
            (*self.aliases, now, LEASE_SECONDS, DEDUP_SECONDS, now),
        ).fetchone()[0]
        if count >= MAX_ITEMS:
            msg = "The private share queue is full."
            raise QuotaExceededError(msg)

    def add_item(self, draft: ItemCreate, *, source_encrypted: bool) -> ShareItem:
        """Insert an expiring private draft without a delivery intent."""
        with self._transaction(write=True) as conn:
            now = time.time()
            self._check_capacity(conn, now)
            item_id = uuid4().hex
            conn.execute(
                """INSERT INTO share_items (
                    item_id, owner_user_id, title, content_markdown, source_kind, source_room_id, source_ref,
                    source_encrypted, status, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                (
                    item_id,
                    self.owner,
                    draft.title,
                    draft.content_markdown,
                    draft.source_kind,
                    draft.source_room_id,
                    draft.source_ref,
                    source_encrypted,
                    now,
                    now,
                    now + draft.expires_in_days * DAY,
                ),
            )
            return self._get_item(conn, item_id)

    def get_item(self, item_id: str) -> ShareItem:
        """Read the item, showing an exhausted intent as failed without writing on a read."""
        with self._transaction() as conn:
            return _visible_item(self._get_item(conn, item_id), time.time())

    def _page(self, *, rules: bool, cursor: str | None, limit: int) -> tuple[list[sqlite3.Row], str | None]:
        table, key = ("sharing_rules", "rule_id") if rules else ("share_items", "item_id")
        retention = ""
        cutoffs: tuple[float, ...] = ()
        if not rules:
            expired, cutoffs = _retention_expired(time.time())
            retention = f" AND NOT {expired}"
        with self._transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM {table} WHERE {self._scope} AND {key} > ?{retention} ORDER BY {key} LIMIT ?",  # noqa: S608
                (*self.aliases, cursor or "", *cutoffs, limit + 1),
            ).fetchall()
        return rows[:limit], rows[limit - 1][key] if len(rows) > limit else None

    def list_items(self, cursor: str | None, limit: int) -> tuple[list[ShareItem], str | None]:
        """Return a byte-bounded page in stable ID order and the next cursor, if any."""
        rows, next_cursor = self._page(rules=False, cursor=cursor, limit=limit)
        now = time.time()
        kept: list[ShareItem] = []
        content_bytes = 0
        for item in map(_item, rows):
            content_bytes += len(item.content_markdown.encode())
            if kept and content_bytes > _MAX_LIST_CONTENT_BYTES:
                return kept, kept[-1].item_id
            kept.append(_visible_item(item, now))
        return kept, next_cursor

    def edit_item(self, item_id: str, patch: ItemPatch, *, encrypted_edit: bool = False) -> ShareItem:
        """Edit pending drafts and retain any encryption protection required by the new content."""
        with self._transaction(write=True, keep=item_id) as conn:
            item = self._get_item(conn, item_id)
            if item.status != ShareStatus.PENDING or item.intent or item.expires_at <= time.time():
                raise ConflictError(_EDIT_CONFLICT)
            changes = patch.model_dump(exclude_unset=True)
            if not changes:
                return item
            if encrypted_edit:
                changes["source_encrypted"] = True
            return self._update(conn, item, **changes)

    def delete_item(self, item_id: str) -> None:
        """Delete owned content, but do not erase a still-reserved delivery."""
        with self._transaction(write=True, keep=item_id) as conn:
            item = self._get_item(conn, item_id)
            if item.status == ShareStatus.SENDING and not _expired_intent(item, time.time()):
                msg = "Dismiss the unconfirmed delivery before deleting this item."
                raise ConflictError(msg)
            conn.execute(
                f"DELETE FROM share_items WHERE {self._scope} AND item_id = ?",  # noqa: S608
                (*self.aliases, item_id),
            )

    def dismiss_item(self, item_id: str) -> ShareItem:
        """Remove a draft from consideration without claiming delivery did not happen."""
        with self._transaction(write=True, keep=item_id) as conn:
            item = self._get_item(conn, item_id)
            if item.status == ShareStatus.DISMISSED:
                return item
            if not (
                item.status in {ShareStatus.PENDING, ShareStatus.FAILED}
                or (
                    item.status == ShareStatus.SENDING
                    and item.intent
                    and time.time() >= item.intent.claimed_at + LEASE_SECONDS
                )
            ):
                msg = "An in-flight or shared item cannot be dismissed."
                raise ConflictError(msg)
            return self._update(conn, item, status=ShareStatus.DISMISSED)

    def delivery_item(self, item_id: str) -> ShareItem:
        """Read a delivery candidate and persist an exhausted dedup window before re-share."""
        with self._transaction(write=True, keep=item_id) as conn:
            item = self._get_item(conn, item_id)
            if _expired_intent(item, time.time()):
                return self._update(conn, item, status=ShareStatus.FAILED)
            return item

    def claim(
        self,
        expected: ShareItem,
        target: ShareRequest,
        intent: DeliveryIntent,
        *,
        rules: list[SharingRule] | None = None,
    ) -> ShareItem:
        """Reserve the intent atomically, or renew the lease without repinning a replay."""
        with self._transaction(write=True, keep=expected.item_id) as conn:
            item = self._get_item(conn, expected.item_id)
            now = time.time()
            if item.status == ShareStatus.SHARED and item.targets(target):
                return item
            if item.revision != expected.revision:
                msg = "The share item changed; reload it and try again."
                raise ConflictError(msg)
            if rules is not None and rules != self._matching_rules(conn, item):
                msg = "Matching standing rules changed before delivery."
                raise ConflictError(msg)
            if item.expires_at <= now or item.status not in {
                ShareStatus.PENDING,
                ShareStatus.FAILED,
                ShareStatus.SENDING,
            }:
                msg = "This item cannot be shared."
                raise ConflictError(msg)
            if item.status == ShareStatus.SENDING:
                assert item.intent is not None
                if not item.targets(target) or item.intent != intent or now < intent.claimed_at + LEASE_SECONDS:
                    msg = "A delivery is already reserved."
                    raise ConflictError(msg)
                if now >= intent.delivery_started_at + DEDUP_SECONDS:
                    msg = "The deduplication window has ended; reload the item."
                    raise PossibleDuplicateError(msg)
                return self._update(conn, item, claimed_at=now)
            if item.status == ShareStatus.FAILED:
                if not target.confirm_possible_duplicate:
                    msg = "A new send requires confirmation of a possible duplicate."
                    raise PossibleDuplicateError(msg)
                self._check_capacity(conn, now)
            return self._update(
                conn,
                item,
                status=ShareStatus.SENDING,
                downgrade_reason=None,
                target_room_id=target.target_room_id,
                target_thread_id=target.target_thread_id,
                **vars(replace(intent, claimed_at=now, delivery_started_at=now)),
            )

    def finish(
        self,
        claim: ShareItem,
        previous: ShareItem,
        *,
        event_id: str | None = None,
        downgrade_reason: str | None = None,
    ) -> ShareItem:
        """Finalize a known delivery or restore the pre-claim state after a definite refusal."""
        with self._transaction(write=True, keep=claim.item_id) as conn:
            item = self._get_item(conn, claim.item_id, include_expired=True)
            assert claim.intent is not None
            if event_id is not None:
                # A late success is authoritative for this intent, even after lease renewal or dismissal.
                if (
                    item.status in {ShareStatus.SENDING, ShareStatus.FAILED, ShareStatus.DISMISSED}
                    and item.intent is not None
                    and item.intent.delivery_txn_id == claim.intent.delivery_txn_id
                ):
                    return self._update(
                        conn,
                        item,
                        status=ShareStatus.SHARED,
                        shared_event_id=event_id,
                        downgrade_reason=None,
                        **dict.fromkeys(_PIN_COLUMNS),
                    )
            elif item.revision == claim.revision and previous.status != ShareStatus.SENDING:
                # A refusal on replay cannot disprove delivery by an earlier attempt with an unknown outcome.
                # Keep the rule's destination as a suggestion, but discard a failed manual override.
                destination = previous if downgrade_reason is None else claim
                return self._update(
                    conn,
                    item,
                    status=previous.status,
                    target_room_id=destination.target_room_id,
                    target_thread_id=destination.target_thread_id,
                    downgrade_reason=previous.downgrade_reason if downgrade_reason is None else downgrade_reason,
                    **(dict.fromkeys(_PIN_COLUMNS) if previous.intent is None else vars(previous.intent)),
                )
            return item

    def note_downgrade(
        self,
        expected: ShareItem,
        reason: str,
        *,
        target_room_id: str | None = None,
        target_thread_id: str | None = None,
    ) -> ShareItem:
        """Record a rule's downgrade and optional suggestion without overriding a newer decision."""
        with self._transaction(write=True, keep=expected.item_id) as conn:
            item = self._get_item(conn, expected.item_id)
            if item.revision == expected.revision and item.status in {ShareStatus.PENDING, ShareStatus.SENDING}:
                if item.status == ShareStatus.PENDING and target_room_id is not None:
                    return self._update(
                        conn,
                        item,
                        downgrade_reason=reason,
                        target_room_id=target_room_id,
                        target_thread_id=target_thread_id,
                    )
                return self._update(conn, item, downgrade_reason=reason)
            return item

    def _matching_rules(self, conn: sqlite3.Connection, item: ShareItem) -> list[SharingRule]:
        rows = conn.execute(
            f"SELECT * FROM sharing_rules WHERE {self._scope} AND enabled AND source_kind = ? ORDER BY rule_id",  # noqa: S608
            (*self.aliases, item.source_kind),
        )
        return [rule for rule in map(_rule, rows) if rule.source_match.matches(item)]

    def matching_rules(self, item: ShareItem) -> list[SharingRule]:
        """Return all matching enabled rules in deterministic order."""
        with self._transaction() as conn:
            return self._matching_rules(conn, item)

    def list_rules(self, cursor: str | None, limit: int) -> tuple[list[SharingRule], str | None]:
        """Return a page of rules in stable ID order and the next cursor, if any."""
        rows, next_cursor = self._page(rules=True, cursor=cursor, limit=limit)
        return list(map(_rule, rows)), next_cursor

    def _get_rule(self, conn: sqlite3.Connection, rule_id: str) -> SharingRule:
        row = conn.execute(
            f"SELECT * FROM sharing_rules WHERE {self._scope} AND rule_id = ?",  # noqa: S608
            (*self.aliases, rule_id),
        ).fetchone()
        if row is None:
            msg = "Standing sharing rule not found."
            raise NotFoundError(msg)
        return _rule(row)

    def get_rule(self, rule_id: str) -> SharingRule:
        """Read an owned rule for editing."""
        with self._transaction() as conn:
            return self._get_rule(conn, rule_id)

    def save_rule(self, rule: SharingRule, previous: SharingRule | None) -> SharingRule:
        """Insert within quota or replace a rule only if the checked version is current."""
        with self._transaction(write=True) as conn:
            data = vars(rule) | {"source_match": rule.source_match.model_dump_json()}
            if previous is None:
                count = conn.execute(
                    f"SELECT count(*) FROM sharing_rules WHERE {self._scope}",  # noqa: S608
                    self.aliases,
                ).fetchone()[0]
                if count >= MAX_RULES:
                    msg = "Too many standing sharing rules."
                    raise QuotaExceededError(msg)
                conn.execute(
                    f"INSERT INTO sharing_rules ({', '.join(data)}) VALUES ({', '.join('?' for _ in data)})",  # noqa: S608
                    tuple(data.values()),
                )
            else:
                if previous != self._get_rule(conn, rule.rule_id):
                    msg = "The standing rule changed; reload it and try again."
                    raise ConflictError(msg)
                assignments = ", ".join(f"{key} = ?" for key in data)
                conn.execute(
                    f"UPDATE sharing_rules SET {assignments} WHERE {self._scope} AND rule_id = ?",  # noqa: S608
                    (*data.values(), *self.aliases, rule.rule_id),
                )
            return rule

    def delete_rule(self, rule_id: str) -> None:
        """Delete an owned standing rule."""
        with self._transaction(write=True) as conn:
            self._get_rule(conn, rule_id)
            conn.execute(
                f"DELETE FROM sharing_rules WHERE {self._scope} AND rule_id = ?",  # noqa: S608
                (*self.aliases, rule_id),
            )
