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
    RulePatch,
    ShareItem,
    ShareRequest,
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


def test_thread_targets_accept_matrix_v3_base64() -> None:
    """A v3 event ID can contain a standard Base64 slash."""
    thread_id = "$abc/def+ghi"
    assert ShareRequest(target_room_id=TARGET, target_thread_id=thread_id).target_thread_id == thread_id
    assert RulePatch(target_thread_id=thread_id).target_thread_id == thread_id


def test_rule_keywords_round_trip_at_normalized_unicode_limit() -> None:
    """Validate the length that will actually be persisted, including Unicode case expansions."""
    at_limit = "\u0130" + "A" * 62
    source = SourceMatch(keywords=(f" {at_limit} ", at_limit, "Notes"))
    assert source.keywords == ("i\u0307" + "a" * 62, "notes")
    assert SourceMatch.model_validate_json(source.model_dump_json()) == source
    with pytest.raises(ValidationError, match="at most 64"):
        SourceMatch(keywords=(at_limit + "A",))


def test_cleanup_is_bounded_cross_owner_and_write_only(tmp_path: Path, clock: Clock) -> None:
    """Reads hide expired items without pruning; writes prune up to 100 across all owners."""
    store = ShareStore(tmp_path, OWNER, set())
    other = ShareStore(tmp_path, OTHER, set())
    foreign = other.add_item(DRAFT, source_encrypted=False)
    clock.now += 1
    for _ in range(105):
        store.add_item(DRAFT, source_encrypted=False)
    clock.now += (_DEFAULT_EXPIRY_DAYS + 2) * DAY
    assert store.list_items(None, 110) == ([], None)
    with pytest.raises(NotFoundError):
        other.get_item(foreign.item_id)
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("SELECT count(*) FROM share_items").fetchone() == (106,)
        store.add_item(DRAFT, source_encrypted=False)
        assert conn.execute("SELECT count(*) FROM share_items").fetchone() == (7,)
        assert conn.execute("SELECT item_id FROM share_items WHERE item_id = ?", (foreign.item_id,)).fetchone() is None
        store.add_item(DRAFT, source_encrypted=False)
        assert conn.execute("SELECT count(*) FROM share_items").fetchone() == (2,)


def test_terminal_quota_keeps_only_the_newest_per_owner(tmp_path: Path, clock: Clock) -> None:
    """Repeated stage and dismiss loops cannot grow retained terminal rows indefinitely."""
    store = ShareStore(tmp_path, OWNER, set())
    other = ShareStore(tmp_path, OTHER, set())
    foreign = other.dismiss_item(other.add_item(DRAFT, source_encrypted=False).item_id)
    dismissed = []
    for _ in range(MAX_ITEMS + 2):
        clock.now += 1
        item = store.add_item(DRAFT, source_encrypted=False)
        dismissed.append(store.dismiss_item(item.item_id))
    items, next_cursor = store.list_items(None, MAX_ITEMS + 2)
    assert next_cursor is None
    assert items == sorted(dismissed[-MAX_ITEMS:], key=lambda item: item.item_id)
    assert other.get_item(foreign.item_id) == foreign


def test_item_pages_are_bounded_by_utf8_content_bytes(tmp_path: Path) -> None:
    """Walk large drafts across size-limited pages without losing or duplicating any."""
    store = ShareStore(tmp_path, OWNER, set())
    draft = DRAFT.model_copy(update={"content_markdown": "é" * (16 * 1024)})
    ids = sorted(store.add_item(draft, source_encrypted=False).item_id for _ in range(35))
    seen = []
    cursor = None
    while True:
        page, next_cursor = store.list_items(cursor, 20)
        assert 0 < sum(len(item.content_markdown.encode()) for item in page) <= 512 * 1024
        seen.extend(item.item_id for item in page)
        if next_cursor is None:
            break
        assert next_cursor == seen[-1]
        assert cursor is None or next_cursor > cursor
        cursor = next_cursor
    assert seen == ids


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

    clock.now = shared.updated_at + 30 * DAY
    for item in (shared, dismissed):
        with pytest.raises(NotFoundError):
            store.get_item(item.item_id)
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("SELECT count(*) FROM share_items WHERE status IN ('shared', 'dismissed')").fetchone() == (
            2,
        )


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


def test_late_success_can_finish_a_retention_expired_intent(tmp_path: Path, clock: Clock) -> None:
    """The finisher preserves a late authoritative Matrix receipt while the pin still exists."""
    store = ShareStore(tmp_path, OWNER, set())
    item = store.add_item(DRAFT, source_encrypted=False)
    clock.now = item.expires_at - 1
    claim = store.claim(item, DESTINATION, _INTENT)
    clock.now = item.expires_at + DAY
    with pytest.raises(NotFoundError):
        store.get_item(item.item_id)
    shared = store.finish(claim, item, event_id="$late_receipt")
    assert shared.status == ShareStatus.SHARED
    assert shared.shared_event_id == "$late_receipt"
    assert store.get_item(item.item_id) == shared


def test_late_success_preserves_matching_receipt_after_dismissal(tmp_path: Path, clock: Clock) -> None:
    """Once Matrix confirms the pinned transaction, dismissal cannot hide the send."""
    store = ShareStore(tmp_path, OWNER, set())
    item = store.add_item(DRAFT, source_encrypted=False)
    claim = store.claim(item, DESTINATION, _INTENT)
    assert claim.intent is not None
    clock.now += LEASE_SECONDS
    dismissed = store.dismiss_item(item.item_id)
    assert dismissed.status == ShareStatus.DISMISSED

    unrelated = replace(claim, intent=replace(claim.intent, delivery_txn_id="OTHER"))
    assert store.finish(unrelated, item, event_id="$unrelated") == dismissed
    shared = store.finish(claim, item, event_id="$late_receipt")
    assert shared.status == ShareStatus.SHARED
    assert shared.shared_event_id == "$late_receipt"
    assert store.get_item(item.item_id) == shared
