"""SQLite isolation, bounded retention, and compare-and-swap delivery transitions."""

from __future__ import annotations

import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.sharing.models import (
    DAY,
    DEDUP_SECONDS,
    LEASE_SECONDS,
    MAX_ITEMS,
    MAX_RULES,
    ConflictError,
    DeliveryIntent,
    DeliveryMode,
    ItemCreate,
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
from mindroom.sharing.store import ShareStore
from tests.sharing.conftest import ALIAS, BOT, DESTINATION, DRAFT, OTHER, OWNER, TARGET

if TYPE_CHECKING:
    from pathlib import Path

    from tests.sharing.conftest import Clock, Matrix

_DEFAULT_EXPIRY_DAYS = 14
_INTENT = DeliveryIntent("TXN", BOT, "DEVICE", "m.room.message", '{"msgtype":"m.notice"}', 0, 0)


def test_journal_owner_aliases_and_private_permissions(matrix: Matrix) -> None:
    """The same queue is visible through a configured alias, without exposing another owner."""
    legacy = ShareStore(matrix.paths.storage_root, ALIAS, set())
    item = legacy.add_item(DRAFT, source_encrypted=False)
    store = matrix.sharing(ALIAS).store
    assert store.get_item(item.item_id).owner_user_id == ALIAS
    assert store.add_item(DRAFT, source_encrypted=False).owner_user_id == OWNER
    items, next_cursor = matrix.sharing().store.list_items(None, 10)
    assert len(items) == 2
    assert next_cursor is None
    other = matrix.sharing(OTHER).store
    other_items, _ = other.list_items(None, 10)
    assert not other_items
    for call in (other.get_item, other.dismiss_item, other.delete_item):
        with pytest.raises(NotFoundError):
            call(item.item_id)
    assert store.path.parent.parent == matrix.paths.storage_root
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    assert store.get_item(item.item_id) == item
    with store._transaction() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert conn.isolation_level is None


def test_per_owner_quotas_and_expiry(tmp_path: Path, clock: Clock) -> None:
    """Enforce actual item/rule quotas and release expired draft capacity."""
    store = ShareStore(tmp_path, OWNER, {ALIAS})
    other = ShareStore(tmp_path, OTHER, set())
    first = store.add_item(DRAFT, source_encrypted=False)
    assert first.expires_at == clock.now + _DEFAULT_EXPIRY_DAYS * DAY
    for _ in range(MAX_ITEMS - 1):
        store.add_item(DRAFT, source_encrypted=False)
    with pytest.raises(QuotaExceededError):
        store.add_item(DRAFT, source_encrypted=False)
    assert other.add_item(DRAFT, source_encrypted=False).owner_user_id == OTHER
    clock.now += _DEFAULT_EXPIRY_DAYS * DAY
    with pytest.raises(ConflictError):
        store.edit_item(first.item_id, ItemPatch(title="Too late"))
    assert store.add_item(DRAFT, source_encrypted=False).status == ShareStatus.PENDING

    rule = SharingRule(
        "rule",
        OWNER,
        "Notes",
        SourceKind.NOTE,
        SourceMatch(),
        TARGET,
        None,
        DeliveryMode.QUEUE_FOR_REVIEW,
        True,
        None,
        False,
        clock.now,
        clock.now,
    )
    for index in range(MAX_RULES):
        store.save_rule(replace(rule, rule_id=f"rule{index}"), None)
    with pytest.raises(QuotaExceededError):
        store.save_rule(rule, None)
    assert other.save_rule(replace(rule, owner_user_id=OTHER), None).owner_user_id == OTHER


@pytest.mark.parametrize("change", [{"title": "x" * 201}, {"content_markdown": "é" * 16385}, {"expires_in_days": 31}])
def test_draft_input_bounds(change: dict[str, object]) -> None:
    """Multibyte text is quota checked by bytes, not only characters."""
    with pytest.raises(ValidationError):
        ItemCreate.model_validate(DRAFT.model_dump() | change)


def test_rule_keywords_round_trip_at_normalized_unicode_limit() -> None:
    """Validate the length that will actually be persisted, including Unicode case expansions."""
    at_limit = "\u0130" + "A" * 62
    source = SourceMatch(keywords=(f" {at_limit} ", at_limit, "Notes"))
    assert source.keywords == ("i\u0307" + "a" * 62, "notes")
    assert SourceMatch.model_validate_json(source.model_dump_json()) == source
    with pytest.raises(ValidationError, match="at most 64"):
        SourceMatch(keywords=(at_limit + "A",))


def test_cleanup_is_bounded_owner_scoped_and_write_only(tmp_path: Path, clock: Clock) -> None:
    """Expired drafts are retained briefly, then removed in write batches of at most 100."""
    store = ShareStore(tmp_path, OWNER, set())
    other = ShareStore(tmp_path, OTHER, set())
    for _ in range(105):
        store.add_item(DRAFT, source_encrypted=False)
    foreign = other.add_item(DRAFT, source_encrypted=False)
    clock.now += (_DEFAULT_EXPIRY_DAYS + 2) * DAY
    items, _ = store.list_items(None, 110)
    assert len(items) == 105
    store.add_item(DRAFT, source_encrypted=False)
    items, _ = store.list_items(None, 110)
    assert len(items) == 6
    assert other.get_item(foreign.item_id) == foreign
    store.add_item(DRAFT, source_encrypted=False)
    items, _ = store.list_items(None, 110)
    assert len(items) == 2


def test_terminal_items_are_retained_from_their_last_update(tmp_path: Path, clock: Clock) -> None:
    """Receipts and dismissals outlive draft expiry, even when the draft had a one-day lifetime."""
    store = ShareStore(tmp_path, OWNER, set())
    short_lived = DRAFT.model_copy(update={"expires_in_days": 1})
    first = store.add_item(short_lived, source_encrypted=False)
    second = store.add_item(short_lived, source_encrypted=False)
    clock.now += DAY / 2
    shared = store.finish(store.claim(first, DESTINATION, _INTENT), first, event_id="$receipt")
    dismissed = store.dismiss_item(second.item_id)
    assert shared.status == ShareStatus.SHARED
    assert dismissed.status == ShareStatus.DISMISSED
    assert shared.updated_at == dismissed.updated_at == clock.now

    for now in (first.expires_at + DAY + 1, shared.updated_at + 30 * DAY - 1):
        clock.now = now
        store.add_item(DRAFT, source_encrypted=False)  # Trigger cleanup with an unrelated write.
        assert store.get_item(shared.item_id) == shared
        assert store.claim(first, DESTINATION, _INTENT) == shared  # Even with the original pre-claim revision.
        assert store.get_item(dismissed.item_id) == dismissed

    clock.now = shared.updated_at + 30 * DAY + 1
    store.add_item(DRAFT, source_encrypted=False)
    for item in (shared, dismissed):
        with pytest.raises(NotFoundError):
            store.get_item(item.item_id)


def test_one_atomic_claim_and_no_mutations_during_lease(tmp_path: Path, clock: Clock) -> None:
    """Two contenders may prepare, but only one can pin and claim a transaction."""
    store = ShareStore(tmp_path, OWNER, set())
    item = store.add_item(DRAFT, source_encrypted=True)
    barrier = Barrier(2)

    def claim(txn: str) -> ShareItem | None:
        barrier.wait(timeout=5)
        try:
            return store.claim(item, DESTINATION, replace(_INTENT, delivery_txn_id=txn))
        except ConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [claim for claim in pool.map(claim, ["ONE", "TWO"]) if claim is not None]
    assert len(winners) == 1
    winner = winners[0]
    assert winner.intent
    assert winner.intent.claimed_at == clock.now
    assert store.get_item(item.item_id) == winner
    with pytest.raises(ConflictError):
        store.edit_item(item.item_id, ItemPatch(title="Not while sending"))
    with pytest.raises(ConflictError):
        store.dismiss_item(item.item_id)
    with pytest.raises(ConflictError):
        store.delete_item(item.item_id)
    assert store.finish(winner, item).status == ShareStatus.PENDING
    assert store.get_item(item.item_id).intent is None


def test_lease_replay_dedup_window_and_stale_finisher(tmp_path: Path, clock: Clock) -> None:
    """Lease renewal never extends the dedup window or lets a stale refusal roll back a replay."""
    store = ShareStore(tmp_path, OWNER, set())
    item = store.add_item(DRAFT, source_encrypted=False)
    first = store.claim(item, DESTINATION, _INTENT)
    pin = first.intent
    assert pin is not None
    clock.now += LEASE_SECONDS
    with pytest.raises(ConflictError):
        store.claim(first, DESTINATION, replace(pin, delivery_device_id="DIFFERENT"))
    replay = store.claim(first, DESTINATION, pin)
    assert replay.intent == replace(pin, claimed_at=clock.now)
    assert store.finish(first, item) == replay
    clock.now = pin.delivery_started_at + DEDUP_SECONDS
    failed = store.delivery_item(item.item_id)
    assert failed.status == ShareStatus.FAILED
    with pytest.raises(PossibleDuplicateError):
        store.claim(failed, DESTINATION, replace(_INTENT, delivery_txn_id="NEW"))
    confirmed = DESTINATION.model_copy(update={"confirm_possible_duplicate": True})
    retry = store.claim(failed, confirmed, replace(_INTENT, delivery_txn_id="NEW"))
    assert retry.intent is not None
    assert retry.intent.delivery_txn_id == "NEW"
    assert store.finish(retry, failed).status == ShareStatus.FAILED
    assert store.get_item(item.item_id).intent == replay.intent
    assert store.dismiss_item(item.item_id).status == ShareStatus.DISMISSED


def test_expired_draft_cannot_renew_unresolved_delivery(tmp_path: Path, clock: Clock) -> None:
    """An expired SENDING item remains pinned even though its lease is eligible for renewal."""
    store = ShareStore(tmp_path, OWNER, set())
    item = store.add_item(DRAFT, source_encrypted=False)
    clock.now = item.expires_at - LEASE_SECONDS
    claimed = store.claim(item, DESTINATION, _INTENT)
    pin = claimed.intent
    assert claimed.status == ShareStatus.SENDING
    assert pin is not None

    clock.now = item.expires_at + 1
    assert pin.claimed_at + LEASE_SECONDS < clock.now < pin.delivery_started_at + DEDUP_SECONDS
    with pytest.raises(ConflictError, match="cannot be shared"):
        store.claim(claimed, DESTINATION, pin)
    assert store.get_item(item.item_id) == claimed  # Includes the original pinned payload and claimed_at.
