"""Standing sharing rules and durable, authorized Matrix delivery."""

from __future__ import annotations

import time
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.requester_identity import canonical_human_requester_id, equivalent_requester_ids
from mindroom.sharing.models import (
    DEDUP_SECONDS,
    LEASE_SECONDS,
    ConflictError,
    DefiniteDeliveryRefusalError,
    DeliveryIntent,
    DeliveryMode,
    DeliveryUnavailableError,
    EncryptionDowngradeRequiredError,
    ForbiddenError,
    PossibleDuplicateError,
    ShareRequest,
    ShareStatus,
    SharingError,
    SharingRule,
)
from mindroom.sharing.store import ShareStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet
    from contextlib import AbstractAsyncContextManager

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.sharing.models import ItemCreate, ItemPatch, RuleCreate, RulePatch, ShareItem


__all__ = ["DeliveryRoom", "MatrixAccess", "SharingService"]


def _no_recheck() -> None:
    pass


class DeliveryRoom(Protocol):
    """A live authorized room and a posting identity held under the admission fence."""

    @property
    def sender_id(self) -> str: ...  # noqa: D102

    @property
    def device_id(self) -> str: ...  # noqa: D102

    @property
    def encrypted(self) -> bool: ...  # noqa: D102

    async def prepare(self, body: str, thread: str | None) -> str:
        """Return the serialized frozen Matrix payload."""

    async def send(self, pin: DeliveryIntent, write_allowed: Callable[[], bool]) -> str | None:
        """Return a receipt, raise DefiniteDeliveryRefusalError, or return None for an unknown outcome."""


class MatrixAccess(Protocol):
    """Transport adapter supplied by the HTTP or tool runtime."""

    async def source_encryption(self, room_id: str | None, aliases: AbstractSet[str]) -> bool | None:
        """Return the live posture, or None when plaintext cannot be proved."""

    def target(
        self,
        room_id: str,
        aliases: AbstractSet[str],
        sender: tuple[str, str] | None = None,
    ) -> AbstractAsyncContextManager[DeliveryRoom]:
        """Hold the authorized room and exact posting identity through pinning and delivery."""


class SharingService:
    """One human requester's sharing operations, with no dependency on a client transport."""

    def __init__(
        self,
        requester_id: str,
        config: Config,
        paths: RuntimePaths,
        matrix: MatrixAccess,
        *,
        current_config: Callable[[], Config],
        recheck_user: Callable[[], None] | None = None,
    ) -> None:
        """Bind the queue to the human principal, not a raw Matrix transport identity."""
        owner = canonical_human_requester_id(requester_id, config, paths)
        if owner is None:
            msg = "Private sharing requires a human requester."
            raise ForbiddenError(msg)
        self.owner = owner
        self.aliases = equivalent_requester_ids(owner, config, paths) | {owner}
        self.store = ShareStore(paths.storage_root, owner, self.aliases)
        self.matrix = matrix
        self.recheck_user: Callable[[], None] = recheck_user or _no_recheck
        self._requester_id = requester_id
        self._paths = paths
        self._current_config = current_config

    def require_current_owner(self) -> Config:
        """Return the live config only if the queue's owner and aliases have not changed."""
        config = self._current_config()
        owner = canonical_human_requester_id(self._requester_id, config, self._paths)
        if owner != self.owner or equivalent_requester_ids(owner, config, self._paths) | {owner} != self.aliases:
            msg = "The sharing requester or their aliases changed. Retry the operation."
            raise ForbiddenError(msg)
        return config

    def _recheck_authority(self) -> None:
        self.require_current_owner()
        self.recheck_user()

    async def stage(
        self,
        draft: ItemCreate,
        *,
        turn_room_id: str | None = None,
        review_reason: str | None = None,
    ) -> ShareItem:
        """Store private content, using the runtime turn room as provenance for agent drafts."""
        source_posture = await self.matrix.source_encryption(draft.source_room_id, self.aliases)
        source_encrypted = source_posture is not False or bool(draft.source_encrypted)
        if not source_encrypted and turn_room_id is not None and turn_room_id != draft.source_room_id:
            # A model-supplied attribution cannot remove the originating turn's encryption protection.
            source_encrypted = (await self.matrix.source_encryption(turn_room_id, self.aliases)) is not False
        self._recheck_authority()
        item = await run_blocking_until_complete(partial(self.store.add_item, draft, source_encrypted=source_encrypted))
        rules = await run_blocking_until_complete(self.store.matching_rules, item)
        if not rules:
            return item
        auto = [rule for rule in rules if rule.delivery_mode == DeliveryMode.AUTO_SHARE]
        targets = {(rule.target_room_id, rule.target_thread_id) for rule in rules}
        if len(targets) > 1 or len(auto) > 1:
            review_reason = "Matching standing sharing rules conflict."
        elif len(auto) != len(rules) or auto[0].consent_granted_at is None:
            review_reason = "A matching standing rule requires review or fresh consent."
        elif turn_room_id is not None and review_reason is None and auto[0].source_match.source_room_id != turn_room_id:
            review_reason = "Automatic sharing from an agent requires a rule matching the turn's verified source room."
        if review_reason is not None:
            suggested_room, suggested_thread = next(iter(targets)) if len(targets) == 1 else (None, None)
            return await run_blocking_until_complete(
                partial(
                    self.store.note_downgrade,
                    item,
                    review_reason,
                    target_room_id=suggested_room,
                    target_thread_id=suggested_thread,
                ),
            )

        rule = auto[0]
        target = ShareRequest(
            target_room_id=rule.target_room_id,
            target_thread_id=rule.target_thread_id,
            confirm_encryption_downgrade=rule.allow_encryption_downgrade,
        )
        return await self._deliver(item, target, rules=rules)

    async def edit_item(self, item_id: str, patch: ItemPatch, *, turn_room_id: str | None = None) -> ShareItem:
        """Treat an encrypted or unreadable edit turn as an additional source of the draft."""
        encrypted_edit = (
            turn_room_id is not None
            and bool(patch.model_fields_set)
            and (await self.matrix.source_encryption(turn_room_id, self.aliases)) is not False
        )
        self._recheck_authority()
        return await run_blocking_until_complete(
            partial(self.store.edit_item, item_id, patch, encrypted_edit=encrypted_edit),
        )

    async def save_rule(
        self,
        edit: RuleCreate | RulePatch,
        *,
        rule_id: str | None = None,
        agent: bool = False,
    ) -> SharingRule:
        """Apply a rule edit without allowing it to carry consent to a changed destination or matcher."""
        now = time.time()
        previous = None if rule_id is None else await run_blocking_until_complete(self.store.get_rule, rule_id)
        changes = edit.model_dump(exclude={"confirm_auto_share", "source_match"}, exclude_unset=previous is not None)
        if edit.source_match is not None:
            changes["source_match"] = edit.source_match
        if previous is None:
            rule = SharingRule(
                rule_id=uuid4().hex,
                owner_user_id=self.owner,
                created_at=now,
                updated_at=now,
                consent_granted_at=None,
                **changes,
            )
        else:
            if changes.get("target_room_id", previous.target_room_id) != previous.target_room_id:
                changes.setdefault("target_thread_id", None)
            rule = replace(previous, updated_at=now, **changes)

        if rule.delivery_mode == DeliveryMode.AUTO_SHARE:
            return await self._save_auto_share_rule(rule, previous, edit, agent=agent)
        rule = replace(rule, consent_granted_at=None, allow_encryption_downgrade=False)
        self._recheck_authority()
        return await run_blocking_until_complete(self.store.save_rule, rule, previous)

    async def _save_auto_share_rule(
        self,
        rule: SharingRule,
        previous: SharingRule | None,
        edit: RulePatch,
        *,
        agent: bool,
    ) -> SharingRule:
        if agent and (previous is None or rule.enabled):
            msg = "Only a client can create or enable automatic sharing."
            raise ForbiddenError(msg)
        if not (rule.source_match.source_room_id or rule.source_match.source_ref_prefix):
            msg = "An automatic rule must match a source room or source reference prefix."
            raise ConflictError(msg)
        # Renaming a rule does not change what it authorizes.
        changed = previous is None or replace(rule, name=previous.name, updated_at=previous.updated_at) != previous
        if edit.confirm_auto_share and not agent:
            async with self.matrix.target(rule.target_room_id, self.aliases):
                rule = replace(
                    rule,
                    consent_granted_at=time.time() if rule.enabled else None,
                    allow_encryption_downgrade=rule.enabled
                    and (edit.allow_encryption_downgrade is True if changed else rule.allow_encryption_downgrade),
                )
                self._recheck_authority()
                return await run_blocking_until_complete(self.store.save_rule, rule, previous)
        if previous is None or previous.delivery_mode != rule.delivery_mode or edit.enabled is True:
            msg = "Explicit confirmation is required to enable automatic sharing."
            raise ForbiddenError(msg)
        if not rule.enabled or changed:
            rule = replace(rule, consent_granted_at=None, allow_encryption_downgrade=False)
        self._recheck_authority()
        return await run_blocking_until_complete(self.store.save_rule, rule, previous)

    async def share(self, item_id: str, target: ShareRequest) -> ShareItem:
        """Share an item or resume an unconfirmed delivery within its deduplication window."""
        item = await run_blocking_until_complete(self.store.delivery_item, item_id)
        if item.status in {ShareStatus.SHARED, ShareStatus.SENDING} and not item.targets(target):
            msg = "This item already has a different delivery target."
            raise ConflictError(msg)
        if item.status == ShareStatus.SHARED:
            return item
        if (
            item.status in {ShareStatus.PENDING, ShareStatus.FAILED}
            and target.expected_revision is not None
            and item.revision != target.expected_revision
        ):
            msg = "This draft changed after it was opened; reload and review it before sharing."
            raise ConflictError(msg)
        if item.status == ShareStatus.DISMISSED or item.expires_at <= time.time():
            msg = "This item can no longer be shared."
            raise ConflictError(msg)
        if item.status == ShareStatus.SENDING:
            assert item.intent is not None
            if time.time() < item.intent.claimed_at + LEASE_SECONDS:
                msg = "A share attempt is in flight."
                raise ConflictError(msg)
        elif item.status == ShareStatus.FAILED and not target.confirm_possible_duplicate:
            msg = "The previous send is unconfirmed; explicitly confirm a possible duplicate."
            raise PossibleDuplicateError(msg)
        return await self._deliver(item, target)

    async def _deliver(
        self,
        item: ShareItem,
        target: ShareRequest,
        *,
        rules: list[SharingRule] | None = None,
    ) -> ShareItem:
        pin = item.intent if item.status == ShareStatus.SENDING else None
        sender = None if pin is None else (pin.delivery_sender_id, pin.delivery_device_id)
        claim = None
        try:
            async with self.matrix.target(target.target_room_id, self.aliases, sender) as room:
                self._recheck_authority()
                source_encrypted = await self.matrix.source_encryption(item.source_room_id, self.aliases)
                if source_encrypted is None and rules is not None:
                    msg = "Automatic sharing could not verify source room encryption."
                    raise DeliveryUnavailableError(msg)
                if (
                    (source_encrypted is not False or item.source_encrypted)
                    and not room.encrypted
                    and not target.confirm_encryption_downgrade
                ):
                    msg = "Sharing this item to a plaintext room needs confirmation."
                    raise EncryptionDowngradeRequiredError(msg)
                wire_type = "m.room.encrypted" if room.encrypted else "m.room.message"
                if pin is None:
                    body = f"Shared by {self.owner}\n\n{item.title}\n\n{item.content_markdown}"
                    payload = await room.prepare(body, target.target_thread_id)
                    pin = DeliveryIntent(uuid4().hex, room.sender_id, room.device_id, wire_type, payload, 0, 0)
                elif pin.delivery_wire_event_type != wire_type:
                    msg = "The room's current encryption cannot replay the pinned transaction."
                    raise DeliveryUnavailableError(msg)
                self._recheck_authority()
                claim = await run_blocking_until_complete(partial(self.store.claim, item, target, pin, rules=rules))
                if claim.status == ShareStatus.SHARED:
                    return claim
                return await self._send(room, claim, previous=item, automatic=rules is not None)
        except SharingError as error:
            if rules is None or claim is not None:
                raise
            # Before a claim, only the original draft revision belongs to this attempt.
            return await run_blocking_until_complete(
                partial(
                    self.store.note_downgrade,
                    item,
                    str(error),
                    target_room_id=target.target_room_id,
                    target_thread_id=target.target_thread_id,
                ),
            )

    async def _send(self, room: DeliveryRoom, claim: ShareItem, *, previous: ShareItem, automatic: bool) -> ShareItem:
        pin = claim.intent
        assert pin is not None
        deadline = min(pin.claimed_at + LEASE_SECONDS, pin.delivery_started_at + DEDUP_SECONDS, claim.expires_at)
        authority_refusal: Exception | None = None

        def write_allowed() -> bool:
            nonlocal authority_refusal
            if time.time() >= deadline or authority_refusal is not None:
                return False
            try:
                self._recheck_authority()
            except Exception as error:
                # Refuse this PUT while letting the adapter account for any earlier admitted PUT.
                authority_refusal = error
                return False
            return True

        event_id = None
        refusal: Exception | None = None
        try:
            self._recheck_authority()
        except Exception as error:
            refusal = error
        else:
            try:
                event_id = await room.send(pin, write_allowed)
            except DefiniteDeliveryRefusalError as error:
                refusal = authority_refusal or error
        if refusal is None and event_id is None:
            msg = "Delivery is unconfirmed; the Matrix transaction was retained."
            if automatic:
                return await run_blocking_until_complete(self.store.note_downgrade, claim, msg)
            raise DeliveryUnavailableError(msg)

        reason = str(refusal) if automatic and isinstance(refusal, SharingError) else None
        result = await run_blocking_until_complete(
            partial(self.store.finish, claim, previous, event_id=event_id, downgrade_reason=reason),
        )
        if refusal is not None and reason is None:
            raise refusal
        return result
