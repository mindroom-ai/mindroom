"""Live sharing authority, consent, and durable outcome classification."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.config.auth import AuthorizationConfig
from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, SKIP_MENTIONS_KEY
from mindroom.matrix.client_delivery import MatrixDeliveryFailure, prepare_message_content
from mindroom.sharing import matrix_access as delivery
from mindroom.sharing.models import (
    DEDUP_SECONDS,
    LEASE_SECONDS,
    ConflictError,
    DeliveryMode,
    DeliveryUnavailableError,
    EncryptionDowngradeRequiredError,
    ForbiddenError,
    ItemPatch,
    PossibleDuplicateError,
    RuleCreate,
    RulePatch,
    ShareRequest,
    ShareStatus,
    SourceKind,
)
from tests.sharing.conftest import ALIAS, BOT, DESTINATION, DRAFT, OTHER, OTHER_TARGET, OWNER, SOURCE, TARGET, THREAD

if TYPE_CHECKING:
    from typing import Any, Literal

    from mindroom.matrix.provenance import FrozenContent
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from tests.sharing.conftest import Clock, Matrix

pytestmark = pytest.mark.asyncio


def _auto_rule(**changes: object) -> RuleCreate:
    return RuleCreate.model_validate(
        {
            "name": "Notes",
            "source_kind": SourceKind.NOTE,
            "target_room_id": TARGET,
            "source_match": {"source_room_id": SOURCE, "source_ref_prefix": "notes/", "keywords": ["Notes", "PRIVATE"]},
            "delivery_mode": DeliveryMode.AUTO_SHARE,
            "confirm_auto_share": True,
            "target_thread_id": THREAD,
        }
        | changes,
    )


async def test_frozen_payload_has_attribution_and_cannot_wake_mentions(matrix: Matrix) -> None:
    """The frozen notice preserves Markdown verbatim without notifying or waking agents."""
    service = matrix.sharing(ALIAS)
    markdown = f"{DRAFT.content_markdown}\n\n[Email](mailto:alice@example.com) · @scope/pkg · `ssh ops@host.example`"
    item = await service.stage(DRAFT.model_copy(update={"content_markdown": markdown}))
    base_send = matrix.client.room_send.side_effect

    async def check_pin(**kwargs: Any) -> object:  # noqa: ANN401
        sending = service.store.get_item(item.item_id)
        assert sending.status == ShareStatus.SENDING
        assert sending.intent is not None
        assert sending.intent.delivery_txn_id == kwargs["tx_id"]
        assert sending.intent.delivery_sender_id == matrix.client.user_id
        assert sending.intent.delivery_device_id == matrix.client.device_id
        assert sending.intent.delivery_wire_event_type == "m.room.message"
        assert json.loads(sending.intent.delivery_frozen_payload_json) == kwargs["content"]
        return await base_send(**kwargs)

    matrix.client.room_send.side_effect = check_pin
    target = ShareRequest(target_room_id=TARGET, target_thread_id=THREAD)
    shared = await service.share(item.item_id, target)
    assert shared.status == ShareStatus.SHARED
    content = matrix.attempts[0]["content"]
    assert content["msgtype"] == "m.notice"
    assert content["m.mentions"] == {}
    assert content[SKIP_MENTIONS_KEY] is True
    assert content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] == 1
    assert content["body"] == f"Shared by {OWNER}\n\n{DRAFT.title}\n\n{markdown}"
    assert 'href="mailto:alice@example.com"' in content["formatted_body"]
    assert content["m.relates_to"]["event_id"] == THREAD
    assert (await service.share(item.item_id, target)).shared_event_id == shared.shared_event_id
    with pytest.raises(ConflictError, match="different delivery target"):
        await service.share(item.item_id, DESTINATION)
    assert len(matrix.attempts) == 1


@pytest.mark.parametrize("encrypted", [False, True])
async def test_oversized_share_stays_pending_without_upload(matrix: Matrix, encrypted: bool) -> None:
    """An oversized but valid draft is never uploaded, truncated, pinned or marked shared."""
    service = matrix.sharing()
    draft = DRAFT.model_copy(update={"content_markdown": "x" * (32 * 1024)})
    item = await service.stage(draft)
    if encrypted:
        matrix.encryption[TARGET] = True
        matrix.client.rooms[TARGET].encrypted = True
        matrix.client.olm = SimpleNamespace(device_id=matrix.client.device_id)

    matrix.client.upload.side_effect = AssertionError("Share preparation must not use media uploads")
    with pytest.raises(ConflictError, match="Shorten the draft"):
        await service.share(item.item_id, DESTINATION)
    matrix.client.upload.assert_not_awaited()
    assert not matrix.attempts
    assert service.store.get_item(item.item_id) == item

    service.store.edit_item(item.item_id, ItemPatch(content_markdown="Shortened draft"))
    assert (await service.share(item.item_id, DESTINATION)).status == ShareStatus.SHARED
    assert matrix.attempts[0]["content"]["body"].endswith("Shortened draft")


@pytest.mark.parametrize("state", [("M_FORBIDDEN", 403), ("M_UNKNOWN", 404), ("M_NOT_FOUND", 503), True])
async def test_source_e2ee_is_fail_closed(matrix: Matrix, state: tuple[str, int] | bool) -> None:
    """Only a verified plaintext source is exempt from the owner's downgrade confirmation."""
    matrix.encryption[SOURCE] = state
    service = matrix.sharing()
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE}))
    assert item.source_encrypted
    with pytest.raises(EncryptionDowngradeRequiredError):
        await service.share(item.item_id, DESTINATION)
    assert service.store.get_item(item.item_id).status == ShareStatus.PENDING
    assert matrix.attempts == []
    shared = await service.share(item.item_id, ShareRequest(target_room_id=TARGET, confirm_encryption_downgrade=True))
    assert shared.status == ShareStatus.SHARED


async def test_source_plaintext_requires_live_requester_membership(matrix: Matrix) -> None:
    """A joined bot cannot classify a plaintext source for an unjoined requester."""
    matrix.roster = {OTHER: None, BOT: None}
    service = matrix.sharing()
    draft = DRAFT.model_copy(update={"source_room_id": SOURCE})
    assert (await service.stage(draft)).view()["source_encrypted"] is True
    matrix.client.room_get_state_event.assert_not_awaited()

    matrix.roster = {ALIAS: None, BOT: None}
    assert (await service.stage(draft)).view()["source_encrypted"] is False


@pytest.mark.parametrize("new_owner", [None, OTHER], ids=["removed", "reassigned"])
@pytest.mark.parametrize("operation", ["stage", "edit"])
async def test_alias_change_during_source_lookup_refuses_draft_write(
    matrix: Matrix,
    new_owner: str | None,
    operation: str,
) -> None:
    """Do not write a draft under a stale owner after reading live source encryption."""
    service = matrix.sharing(ALIAS)
    draft = DRAFT.model_copy(update={"source_room_id": SOURCE})
    before = await service.stage(draft) if operation == "edit" else None
    lookup = matrix.client.room_get_state_event.side_effect

    async def change_alias(room_id: str, event_type: str) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        result = await lookup(room_id, event_type)
        assert room_id == SOURCE
        auth = AuthorizationConfig(aliases={} if new_owner is None else {new_owner: [ALIAS]})
        matrix.config = matrix.config.model_copy(update={"authorization": auth})
        return result

    matrix.client.room_get_state_event.side_effect = change_alias
    write = (
        service.stage(draft)
        if before is None
        else service.edit_item(before.item_id, ItemPatch(title="Edited"), turn_room_id=SOURCE)
    )
    with pytest.raises(ForbiddenError, match="aliases changed"):
        await write
    assert service.store.list_items(None, 1) == ([] if before is None else [before], None)


@pytest.mark.parametrize("new_owner", [None, OTHER], ids=["removed", "reassigned"])
@pytest.mark.parametrize("boundary", ["source_lookup", "put_admission"])
async def test_alias_change_during_delivery_refuses_claim_or_put(
    matrix: Matrix,
    new_owner: str | None,
    boundary: str,
) -> None:
    """Recheck the live owner both before pinning and at the transport's PUT gate."""
    service = matrix.sharing(ALIAS)
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE}))
    lookup = matrix.client.room_get_state_event.side_effect

    async def change_alias(room_id: str, event_type: str) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        result = await lookup(room_id, event_type)
        current = service.store.get_item(item.item_id)
        if boundary == "source_lookup" and room_id == SOURCE:
            assert current == item
        elif boundary == "put_admission" and room_id == TARGET and current.status == ShareStatus.SENDING:
            assert current.intent is not None
        else:
            return result
        auth = AuthorizationConfig(aliases={} if new_owner is None else {new_owner: [ALIAS]})
        matrix.config = matrix.config.model_copy(update={"authorization": auth})
        return result

    matrix.client.room_get_state_event.side_effect = change_alias
    with pytest.raises(ForbiddenError, match="aliases changed"):
        await service.share(item.item_id, DESTINATION)
    current = service.store.get_item(item.item_id)
    if boundary == "source_lookup":
        assert current == item  # A claim and rollback would still change the revision.
        matrix.client.room_send.assert_not_awaited()
    else:
        matrix.client.room_send.assert_awaited_once()  # Reached PUT admission, not the homeserver.
        assert current.status == ShareStatus.PENDING
        assert current.intent is None
    assert not matrix.attempts


async def test_source_is_checked_again_and_unreadable_target_never_sends(matrix: Matrix) -> None:
    """A stale plaintext observation at staging does not authorize a later downgrade."""
    service = matrix.sharing()
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE}))
    assert not item.source_encrypted
    matrix.encryption[SOURCE] = ("M_FORBIDDEN", 403)
    with pytest.raises(EncryptionDowngradeRequiredError):
        await service.share(item.item_id, DESTINATION)
    matrix.encryption[TARGET] = ("M_UNKNOWN", 404)
    with pytest.raises(DeliveryUnavailableError, match="encryption"):
        await service.share(item.item_id, ShareRequest(target_room_id=TARGET, confirm_encryption_downgrade=True))
    assert not matrix.attempts
    assert service.store.get_item(item.item_id).intent is None


async def test_target_needs_both_event_powers_on_a_joined_alias(matrix: Matrix) -> None:
    """An unjoined canonical owner cannot lend their power to a joined bridge alias."""
    matrix.roster = {ALIAS: None}
    matrix.powers = {"users": {OWNER: 100, ALIAS: 20}, "events": {"m.room.message": 20, "m.room.encrypted": 50}}
    matrix.client.olm = SimpleNamespace(device_id=matrix.client.device_id)
    matrix.client.rooms[TARGET].encrypted = True
    matrix.encryption[TARGET] = True
    service = matrix.sharing(ALIAS)
    item = await service.stage(DRAFT)
    with pytest.raises(ForbiddenError, match="allowed to send"):
        await service.share(item.item_id, DESTINATION)
    matrix.creators = (ALIAS,)
    assert (await service.share(item.item_id, DESTINATION)).status == ShareStatus.SHARED


@pytest.mark.parametrize("membership", ["leave", None], ids=["left", "missing"])
async def test_target_rejects_stale_joined_roster(
    matrix: Matrix,
    monkeypatch: pytest.MonkeyPatch,
    membership: str | None,
) -> None:
    """A requester with sufficient power must still be joined in the power-level snapshot."""
    matrix.powers = {"users": {OWNER: 100}, "events": {"m.room.message": 50}}
    state = matrix.state

    async def read_state(room_id: str) -> RoomStateSnapshot:
        snapshot = await state(room_id)
        assert snapshot is not None
        events = dict(snapshot.events)
        key = ("m.room.member", OWNER)
        if membership is None:
            del events[key]
        else:
            events[key] = {"membership": membership}
        return replace(snapshot, events=events)

    monkeypatch.setattr(matrix, "state", read_state)
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    with pytest.raises(ForbiddenError):
        await service.share(item.item_id, DESTINATION)
    assert not matrix.attempts
    assert service.store.get_item(item.item_id) == item


async def test_contact_rooms_and_unavailable_live_checks(matrix: Matrix) -> None:
    """Contact rooms are forbidden even to otherwise authorized owners; missing live state fails closed."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    matrix.contact_room(TARGET)
    with pytest.raises(ForbiddenError, match="contact room"):
        await service.share(item.item_id, DESTINATION)
    target = ShareRequest(target_room_id=OTHER_TARGET)
    matrix.roster = None
    with pytest.raises(DeliveryUnavailableError, match="membership"):
        await service.share(item.item_id, target)
    matrix.roster = {OWNER: None}
    matrix.state_down = True
    with pytest.raises(DeliveryUnavailableError, match="power"):
        await service.share(item.item_id, target)
    assert matrix.attempts == []


@pytest.mark.parametrize("inbound_status", ["pending", "active"])
async def test_only_active_inbound_contact_blocks_sharing_to_room(
    matrix: Matrix,
    inbound_status: Literal["pending", "active"],
) -> None:
    """An unaccepted remote contact cannot turn an otherwise authorized target into a contact room."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    matrix.contact_room(TARGET, inbound_status=inbound_status)
    if inbound_status == "active":
        with pytest.raises(ForbiddenError, match="contact room"):
            await service.share(item.item_id, DESTINATION)
        assert not matrix.attempts
    else:
        assert (await service.share(item.item_id, DESTINATION)).status == ShareStatus.SHARED
        assert len(matrix.attempts) == 1


async def test_ambiguous_send_replays_exact_intent(matrix: Matrix, clock: Clock) -> None:
    """An accepted but unacknowledged send survives the request and deduplicates on a new service."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    matrix.lost_response = True
    with pytest.raises(DeliveryUnavailableError, match="unconfirmed"):
        await service.share(item.item_id, DESTINATION)
    pin = service.store.get_item(item.item_id).intent
    assert pin is not None
    with pytest.raises(ConflictError, match="in flight"):
        await service.share(item.item_id, DESTINATION)
    clock.now += LEASE_SECONDS
    original_device = matrix.client.device_id
    matrix.client.device_id = "NEW_DEVICE"
    with pytest.raises(DeliveryUnavailableError, match="pinned Matrix sender"):
        await matrix.sharing().share(item.item_id, DESTINATION)
    matrix.client.device_id = original_device
    shared = await matrix.sharing().share(item.item_id, DESTINATION)
    assert shared.status == ShareStatus.SHARED
    assert len(matrix.events) == 1
    assert matrix.attempts == [matrix.attempts[0], matrix.attempts[0]]


async def test_recovered_auto_share_clears_downgrade_reason(matrix: Matrix, clock: Clock) -> None:
    """A deduplicated receipt clears the unconfirmed warning from the stored and returned item."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule())
    matrix.lost_response = True
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))
    assert item.status == ShareStatus.SENDING
    assert item.downgrade_reason == "Delivery is unconfirmed; the Matrix transaction was retained."
    (receipt,) = matrix.events.values()

    clock.now += LEASE_SECONDS
    target = ShareRequest(target_room_id=TARGET, target_thread_id=THREAD)
    shared = await service.share(item.item_id, target)

    assert matrix.attempts == [matrix.attempts[0], matrix.attempts[0]]
    assert shared.status == ShareStatus.SHARED
    assert shared.shared_event_id == receipt
    assert shared.downgrade_reason is None
    assert service.store.get_item(item.item_id) == shared
    assert service.store.list_items(cursor=None, limit=10) == ([shared], None)


async def test_expired_draft_cannot_retry_unconfirmed_delivery(matrix: Matrix, clock: Clock) -> None:
    """An expired draft keeps its unresolved intent but cannot renew the lease or send again."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    clock.now = item.expires_at - LEASE_SECONDS
    base_send = matrix.client.room_send.side_effect

    async def timeout_before_delivery(**_kwargs: Any) -> None:  # noqa: ANN401
        assert matrix._authorize_put is not None
        assert matrix._authorize_put()
        msg = "Timed out without a delivery receipt"
        raise TimeoutError(msg)

    matrix.client.room_send.side_effect = timeout_before_delivery
    with pytest.raises(DeliveryUnavailableError, match="unconfirmed"):
        await service.share(item.item_id, DESTINATION)
    previous = service.store.get_item(item.item_id)
    assert previous.status == ShareStatus.SENDING
    assert previous.intent is not None
    assert previous.intent.claimed_at == clock.now
    matrix.client.room_send.side_effect = base_send

    clock.now = item.expires_at + 1
    assert previous.intent.claimed_at + LEASE_SECONDS < clock.now < previous.intent.delivery_started_at + DEDUP_SECONDS
    with pytest.raises(ConflictError, match="can no longer be shared"):
        await matrix.sharing().share(item.item_id, DESTINATION)
    assert service.store.get_item(item.item_id) == previous
    matrix.client.room_send.assert_awaited_once()
    assert not matrix.attempts
    assert not matrix.events


async def test_shared_receipt_is_idempotent_after_draft_expiry(matrix: Matrix, clock: Clock) -> None:
    """A completed receipt is still readable and cannot be retargeted after expiry."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    shared = await service.share(item.item_id, DESTINATION)
    assert shared.status == ShareStatus.SHARED

    clock.now = item.expires_at + 1
    assert service.store.get_item(item.item_id) == shared
    assert await service.share(item.item_id, DESTINATION) == shared
    with pytest.raises(ConflictError, match="different delivery target"):
        await service.share(item.item_id, ShareRequest(target_room_id=OTHER_TARGET))
    assert len(matrix.attempts) == 1


async def test_definite_refusal_and_confirmed_retry_after_dedup_window(matrix: Matrix, clock: Clock) -> None:
    """A first 4xx can roll back; a refusal after an ambiguous send cannot erase the earlier uncertainty."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    matrix.refused_status = 403
    with pytest.raises(DeliveryUnavailableError, match="refused"):
        await service.share(item.item_id, DESTINATION)
    assert service.store.get_item(item.item_id).status == ShareStatus.PENDING
    assert service.store.get_item(item.item_id).intent is None
    matrix.refused_status = None
    matrix.lost_response = True
    with pytest.raises(DeliveryUnavailableError, match="unconfirmed"):
        await service.share(item.item_id, DESTINATION)
    clock.now += LEASE_SECONDS
    matrix.refused_status = 403
    with pytest.raises(DeliveryUnavailableError, match="refused"):
        await service.share(item.item_id, DESTINATION)
    assert service.store.get_item(item.item_id).status == ShareStatus.SENDING
    assert matrix.attempts[1]["tx_id"] == matrix.attempts[2]["tx_id"] != matrix.attempts[0]["tx_id"]
    clock.now += DEDUP_SECONDS
    failed = service.store.get_item(item.item_id)
    assert failed.status == ShareStatus.FAILED
    target = ShareRequest(target_room_id=TARGET, expected_revision=failed.revision)
    with pytest.raises(PossibleDuplicateError):
        await service.share(item.item_id, target)
    matrix.refused_status = None
    shared = await service.share(item.item_id, target.model_copy(update={"confirm_possible_duplicate": True}))
    assert shared.status == ShareStatus.SHARED
    assert len(matrix.events) == 2


async def test_plaintext_intent_cannot_be_replayed_as_encrypted(matrix: Matrix, clock: Clock) -> None:
    """The wire event type is pinned rather than recomputed for an unknown outcome."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    matrix.lost_response = True
    with pytest.raises(DeliveryUnavailableError):
        await service.share(item.item_id, DESTINATION)
    matrix.encryption[TARGET] = True
    matrix.client.olm = SimpleNamespace(device_id=matrix.client.device_id)
    clock.now += LEASE_SECONDS
    with pytest.raises(DeliveryUnavailableError, match="replay the pinned transaction"):
        await service.share(item.item_id, DESTINATION)
    assert len(matrix.attempts) == 1


@pytest.mark.parametrize("mode", [DeliveryMode.QUEUE_FOR_REVIEW, DeliveryMode.AUTO_SHARE])
async def test_rule_edit_without_confirmation_rechecks_authority(matrix: Matrix, mode: DeliveryMode) -> None:
    """An unconfirmed update cannot persist after the caller loses authority."""
    service = matrix.sharing()
    original = await service.save_rule(_auto_rule(delivery_mode=mode))

    def deny() -> None:
        msg = "Caller authority was revoked."
        raise ForbiddenError(msg)

    service.recheck_user = deny
    with pytest.raises(ForbiddenError, match="authority was revoked"):
        await service.save_rule(RulePatch(name="Updated"), rule_id=original.rule_id)
    assert service.store.get_rule(original.rule_id) == original


async def test_structured_match_dual_consent_and_invalidation(matrix: Matrix, clock: Clock) -> None:
    """Auto-share and encryption downgrade consent are distinct, and edits cannot inherit either."""
    service = matrix.sharing()
    with pytest.raises(ForbiddenError, match="confirmation"):
        await service.save_rule(_auto_rule(confirm_auto_share=False))
    with pytest.raises(ConflictError, match="source room or source reference"):
        await service.save_rule(_auto_rule(source_match={"keywords": ["note"]}))
    rule = await service.save_rule(_auto_rule())
    assert rule.consent_granted_at == clock.now
    assert rule.source_match.keywords == ("notes", "private")
    renamed = await service.save_rule(RulePatch(name="Friendly name"), rule_id=rule.rule_id)
    assert renamed.consent_granted_at == rule.consent_granted_at

    draft = DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/meeting"})
    matrix.encryption[SOURCE] = True
    stage = await service.stage(draft)
    assert stage.status == ShareStatus.PENDING
    assert "plaintext" in (stage.downgrade_reason or "")
    assert (stage.target_room_id, stage.target_thread_id) == (TARGET, THREAD)
    assert not matrix.attempts
    await service.save_rule(RulePatch(confirm_auto_share=True, allow_encryption_downgrade=True), rule_id=rule.rule_id)
    for changes in (
        {"source_ref": "notes-other/meeting"},
        {"source_room_id": OTHER_TARGET},
        {"content_markdown": "Notes without a match"},
        {"source_kind": SourceKind.AGENT_DRAFT},
    ):
        assert (await service.stage(draft.model_copy(update=changes))).status == ShareStatus.PENDING
    sent = await service.stage(draft)
    assert sent.status == ShareStatus.SHARED
    assert sent.target_thread_id == THREAD
    changed = await service.save_rule(RulePatch(target_room_id=OTHER_TARGET), rule_id=rule.rule_id)
    assert changed.consent_granted_at is None
    assert not changed.allow_encryption_downgrade
    stage = await service.stage(draft)
    assert stage.status == ShareStatus.PENDING
    assert "fresh consent" in (stage.downgrade_reason or "")
    review = await service.save_rule(
        RulePatch(delivery_mode=DeliveryMode.QUEUE_FOR_REVIEW, allow_encryption_downgrade=True),
        rule_id=rule.rule_id,
    )
    assert review.consent_granted_at is None
    assert not review.allow_encryption_downgrade


async def test_rule_room_change_clears_old_thread(matrix: Matrix) -> None:
    """Reconfirming auto-share to a new room must not carry the old room's thread into the Matrix event."""
    service = matrix.sharing()
    rule = await service.save_rule(_auto_rule())
    assert rule.target_thread_id == THREAD

    patch = RulePatch(target_room_id=OTHER_TARGET, confirm_auto_share=True)
    moved = await service.save_rule(patch, rule_id=rule.rule_id)
    assert moved.target_thread_id is None

    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))
    assert item.status == ShareStatus.SHARED
    (attempt,) = matrix.attempts
    assert attempt["room_id"] == OTHER_TARGET
    assert "m.relates_to" not in attempt["content"]


async def test_matching_review_rule_blocks_auto_share_to_same_destination(matrix: Matrix) -> None:
    """Even when both rules agree on the room and thread, review takes precedence."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule())
    await service.save_rule(_auto_rule(name="Review first", delivery_mode=DeliveryMode.QUEUE_FOR_REVIEW))

    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))

    assert item.status == ShareStatus.PENDING
    assert item.intent is None
    assert "requires review" in (item.downgrade_reason or "")
    assert not matrix.attempts


async def test_review_rule_suggests_a_destination_without_pinning_it(matrix: Matrix) -> None:
    """A suggested room and thread are visible on the draft but do not constrain manual sharing."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule(delivery_mode=DeliveryMode.QUEUE_FOR_REVIEW))
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))

    assert item.status == ShareStatus.PENDING
    assert item.view()["target_room_id"] == TARGET
    assert item.view()["target_thread_id"] == THREAD
    assert item.view(compact=True).keys() == {"item_id", "source_kind", "status", "expires_at"}
    assert not matrix.attempts
    shared = await service.share(item.item_id, ShareRequest(target_room_id=OTHER_TARGET))
    assert shared.status == ShareStatus.SHARED
    assert (shared.target_room_id, shared.target_thread_id) == (OTHER_TARGET, None)
    assert matrix.attempts[0]["room_id"] == OTHER_TARGET


@pytest.mark.parametrize(
    "failure",
    ["member", "offline", "conflict", "second_auto", "lost_response", "unreadable_source", "refused"],
)
async def test_automatic_delivery_downgrades_safely(matrix: Matrix, failure: str) -> None:
    """Live authorization and unambiguous rules are checked at use, not just when consenting."""
    service = matrix.sharing()
    rule = await service.save_rule(_auto_rule(allow_encryption_downgrade=True))
    if failure == "member":
        matrix.roster = {OTHER: None}
    elif failure == "offline":
        matrix.running = False
    elif failure == "conflict":
        await service.save_rule(_auto_rule(target_room_id=OTHER_TARGET, delivery_mode=DeliveryMode.QUEUE_FOR_REVIEW))
    elif failure == "second_auto":
        await service.save_rule(_auto_rule())
    elif failure == "unreadable_source":
        matrix.encryption[SOURCE] = ("M_FORBIDDEN", 403)
    elif failure == "refused":
        matrix.refused_status = 403
    else:
        matrix.lost_response = True
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))
    if failure == "lost_response":
        assert item.status == ShareStatus.SENDING
        assert item.intent is not None
    else:
        assert item.status == ShareStatus.PENDING
        assert item.intent is None
        assert len(matrix.attempts) == int(failure == "refused")
    if failure == "conflict":
        assert (item.target_room_id, item.target_thread_id) == (None, None)
    assert item.downgrade_reason
    assert service.store.get_item(item.item_id) == item
    if failure == "refused":
        suggestion = (rule.target_room_id, rule.target_thread_id)
        assert (item.target_room_id, item.target_thread_id) == suggestion
        override = ShareRequest(target_room_id=OTHER_TARGET)
        with pytest.raises(DeliveryUnavailableError, match="refused"):
            await service.share(item.item_id, override)
        restored = service.store.get_item(item.item_id)
        assert (restored.target_room_id, restored.target_thread_id) == suggestion
        matrix.refused_status = None
        shared = await service.share(item.item_id, override)
        assert shared.status == ShareStatus.SHARED
        assert (shared.target_room_id, shared.target_thread_id) == (OTHER_TARGET, None)


async def test_rule_revocation_before_claim_prevents_send(matrix: Matrix, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standings rules are rechecked atomically when the frozen delivery is pinned."""
    service = matrix.sharing()
    rule = await service.save_rule(_auto_rule())

    async def revoke(*args: Any, **kwargs: Any) -> FrozenContent:  # noqa: ANN401
        result = await prepare_message_content(*args, **kwargs)
        assert not isinstance(result, MatrixDeliveryFailure)
        service.store.delete_rule(rule.rule_id)
        return result

    monkeypatch.setattr(delivery, "prepare_message_content", revoke)
    item = await service.stage(DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"}))
    assert item.status == ShareStatus.PENDING
    assert "changed before delivery" in (item.downgrade_reason or "")
    assert not matrix.attempts


async def test_auto_claim_conflict_does_not_invalidate_manual_rollback(
    matrix: Matrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed auto-claim must not write into a manual claim while its definite refusal is in flight."""
    service = matrix.sharing()
    await service.save_rule(_auto_rule())
    draft = DRAFT.model_copy(update={"source_room_id": SOURCE, "source_ref": "notes/test"})
    auto_preparing = asyncio.Event()
    manual_claimed = asyncio.Event()
    allow_refusal = asyncio.Event()
    matrix.refused_status = 403
    send = matrix.client.room_send.side_effect

    async def prepare(
        client: nio.AsyncClient,
        room_id: str,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> FrozenContent | MatrixDeliveryFailure:
        if room_id == TARGET:
            auto_preparing.set()
            await manual_claimed.wait()
        return await prepare_message_content(client, room_id, *args, **kwargs)

    async def delayed_refusal(**kwargs: Any) -> nio.RoomSendError:  # noqa: ANN401
        assert kwargs["room_id"] == OTHER_TARGET
        response = await send(**kwargs)
        assert isinstance(response, nio.RoomSendError)
        manual_claimed.set()
        await allow_refusal.wait()
        return response

    async def share_manually(item_id: str) -> None:
        with pytest.raises(DeliveryUnavailableError, match="refused"):
            await matrix.sharing().share(item_id, ShareRequest(target_room_id=OTHER_TARGET))

    monkeypatch.setattr(delivery, "prepare_message_content", prepare)
    matrix.client.room_send.side_effect = delayed_refusal
    async with asyncio.TaskGroup() as tasks:
        auto = tasks.create_task(service.stage(draft))
        await auto_preparing.wait()
        (item,), _ = service.store.list_items(None, 1)
        tasks.create_task(share_manually(item.item_id))
        try:
            while_manual_was_claimed = await auto
        finally:
            allow_refusal.set()

    assert while_manual_was_claimed.status == ShareStatus.SENDING
    assert while_manual_was_claimed.revision == item.revision + 1
    restored = service.store.get_item(item.item_id)
    assert restored.status == ShareStatus.PENDING
    assert restored.intent is None
    assert restored.downgrade_reason is None


async def test_definite_encryption_guard_before_transport_releases_fresh_claim(matrix: Matrix) -> None:
    """A plaintext pin cannot send when target encryption turns on before the request reaches transport."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)

    def enable_encryption() -> None:
        if service.store.get_item(item.item_id).status == ShareStatus.SENDING:
            matrix.encryption[TARGET] = True
            matrix.client.rooms[TARGET].encrypted = True

    service.recheck_user = enable_encryption
    with pytest.raises(DeliveryUnavailableError, match="refused"):
        await service.share(item.item_id, DESTINATION)
    current = service.store.get_item(item.item_id)
    assert current.status == ShareStatus.PENDING
    assert current.intent is None
    assert not matrix.attempts


async def test_draft_expiring_after_claim_refuses_put(matrix: Matrix, clock: Clock) -> None:
    """The draft must still be live after the last Matrix lookup, even on a fresh lease."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    clock.now = item.expires_at - 1
    lookup = matrix.client.room_get_state_event.side_effect

    async def expire_during_final_lookup(
        room_id: str,
        event_type: str,
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        result = await lookup(room_id, event_type)
        current = service.store.get_item(item.item_id)
        if current.status == ShareStatus.SENDING:
            assert current.intent is not None
            assert item.expires_at < current.intent.claimed_at + LEASE_SECONDS
            clock.now = item.expires_at
        return result

    matrix.client.room_get_state_event.side_effect = expire_during_final_lookup
    with pytest.raises(DeliveryUnavailableError, match="refused the share attempt"):
        await service.share(item.item_id, DESTINATION)
    matrix.client.room_send.assert_awaited_once()
    assert not matrix.attempts
    current = service.store.get_item(item.item_id)
    assert current.status == ShareStatus.PENDING
    assert current.intent is None


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("failure", ["lookup", "preparation"])
async def test_definite_pre_put_failure_preserves_only_earlier_uncertainty(
    matrix: Matrix,
    clock: Clock,
    replay: bool,
    failure: str,
) -> None:
    """Neither a failed final lookup nor a nio preparation refusal attempted a PUT."""
    service = matrix.sharing()
    item = await service.stage(DRAFT)
    if replay:
        matrix.lost_response = True
        with pytest.raises(DeliveryUnavailableError, match="unconfirmed"):
            await service.share(item.item_id, DESTINATION)
        clock.now += LEASE_SECONDS
    previous = service.store.get_item(item.item_id)

    if failure == "lookup":
        get_state = matrix.client.room_get_state_event
        plaintext = await get_state.side_effect(TARGET, "m.room.encryption")
        get_state.side_effect = [plaintext, TimeoutError("Final live state lookup timed out")]
    else:
        matrix.client.room_send.side_effect = nio.LocalProtocolError("Room state has not been established")
    with pytest.raises(DeliveryUnavailableError, match=r"before sending|refused"):
        await service.share(item.item_id, DESTINATION)
    assert len(matrix.attempts) == int(replay)
    current = service.store.get_item(item.item_id)
    if replay:
        assert previous.intent is not None
        assert current.status == ShareStatus.SENDING
        assert current.intent == replace(previous.intent, claimed_at=clock.now)
    else:
        assert current.status == ShareStatus.PENDING
        assert current.intent is None
        assert service.store.edit_item(item.item_id, ItemPatch(title="Still editable")).title == "Still editable"
