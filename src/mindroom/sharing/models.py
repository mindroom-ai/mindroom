"""Records, validated inputs, and errors for private sharing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
    "DAY",
    "DEDUP_SECONDS",
    "LEASE_SECONDS",
    "MAX_ITEMS",
    "MAX_RULES",
    "ConflictError",
    "Cursor",
    "DefiniteDeliveryRefusalError",
    "DeliveryIntent",
    "DeliveryMode",
    "DeliveryUnavailableError",
    "EncryptionDowngradeRequiredError",
    "ForbiddenError",
    "ItemCreate",
    "ItemPatch",
    "NotFoundError",
    "PossibleDuplicateError",
    "QuotaExceededError",
    "RuleCreate",
    "RulePatch",
    "ShareItem",
    "ShareRequest",
    "ShareStatus",
    "ShareTarget",
    "SharingError",
    "SharingRule",
    "SourceKind",
    "SourceMatch",
]


DAY = 86400
_DEFAULT_EXPIRY_DAYS = 14
_MAX_EXPIRY_DAYS = 30
_MAX_CONTENT_BYTES = 32 * 1024
MAX_ITEMS = 200
MAX_RULES = 50
LEASE_SECONDS = 60
DEDUP_SECONDS = 3600


class SourceKind(StrEnum):
    """Origin of the content staged for sharing."""

    CALL_EXCERPT = "call_excerpt"
    NOTE = "note"
    AGENT_DRAFT = "agent_draft"
    EXTERNAL = "external"


class ShareStatus(StrEnum):
    """Delivery state of a queue item."""

    PENDING = "pending"
    SENDING = "sending"
    SHARED = "shared"
    DISMISSED = "dismissed"
    FAILED = "failed"


class DeliveryMode(StrEnum):
    """Whether a matching rule can deliver without a separate share request."""

    QUEUE_FOR_REVIEW = "queue_for_review"
    AUTO_SHARE = "auto_share"


_RoomID = Annotated[str, StringConstraints(pattern=r"^![^\s/?#%\\\x00-\x1f\x7f]+$", max_length=255)]
_ThreadID = Annotated[str, StringConstraints(pattern=r"^\$[^\s/?#%\\\x00-\x1f\x7f]+$", max_length=255)]
_Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
_Content = Annotated[str, StringConstraints(min_length=1, max_length=_MAX_CONTENT_BYTES)]
_SourceRef = Annotated[str, StringConstraints(min_length=1, max_length=1024)]
_Keyword = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=64),
    BeforeValidator(lambda keyword: keyword.strip().lower() if isinstance(keyword, str) else keyword),
]
_ExpiryDays = Annotated[int, Field(strict=True, ge=1, le=_MAX_EXPIRY_DAYS)]
Cursor = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class _SharingInput(BaseModel):
    """Sharing input never accepts extra fields or coercions to strings."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceMatch(_SharingInput):
    """All specified fields must match, with keywords searched literally."""

    source_room_id: _RoomID | None = None
    source_ref_prefix: _SourceRef | None = None
    keywords: Annotated[tuple[_Keyword, ...], Field(max_length=16)] = ()

    @field_validator("keywords")
    @classmethod
    def normalize_keywords(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Discard duplicate keywords and make their order immaterial to consent."""
        return tuple(sorted(set(value)))

    def matches(self, item: ShareItem) -> bool:
        """Check exact room, literal prefix, and case-insensitive keyword substrings."""
        text = f"{item.title}\n{item.content_markdown}".lower()
        return (
            (self.source_room_id is None or self.source_room_id == item.source_room_id)
            and (self.source_ref_prefix is None or (item.source_ref or "").startswith(self.source_ref_prefix))
            and all(keyword in text for keyword in self.keywords)
        )


class ItemPatch(_SharingInput):
    """Only content and title can change after staging, not source provenance."""

    title: _Title | None = None
    content_markdown: _Content | None = None

    @model_validator(mode="after")
    def validate_content(self) -> Self:
        """Reject null edits and apply the byte quota to UTF-8 content."""
        if any(getattr(self, key) is None for key in self.model_fields_set & {"title", "content_markdown"}):
            msg = "Title and content cannot be null."
            raise ValueError(msg)
        if self.content_markdown is not None and len(self.content_markdown.encode()) > _MAX_CONTENT_BYTES:
            msg = "Content exceeds 32 KiB."
            raise ValueError(msg)
        return self


class ItemCreate(ItemPatch):
    """A private draft with a bounded lifetime and optional source provenance."""

    title: _Title
    content_markdown: _Content
    source_kind: SourceKind
    source_room_id: _RoomID | None = None
    source_ref: _SourceRef | None = None
    source_encrypted: StrictBool | None = None
    expires_in_days: _ExpiryDays = _DEFAULT_EXPIRY_DAYS

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """Only the server can verify that a Matrix room is plaintext."""
        if self.source_room_id is not None and self.source_encrypted is False:
            msg = "Source encryption must be verified by the server when a source room is given."
            raise ValueError(msg)
        return self


class ShareTarget(_SharingInput):
    """A room and optional thread root for a delivery."""

    target_room_id: _RoomID
    target_thread_id: _ThreadID | None = None


class ShareRequest(ShareTarget):
    """Explicit confirmation is required for each exceptional delivery risk."""

    confirm_encryption_downgrade: StrictBool = False
    confirm_possible_duplicate: StrictBool = False
    expected_revision: StrictInt | None = Field(default=None, ge=1)


class RulePatch(_SharingInput):
    """Client-editable fields; consent itself is not client-editable."""

    name: _Title | None = None
    source_kind: SourceKind | None = None
    source_match: SourceMatch | None = None
    target_room_id: _RoomID | None = None
    target_thread_id: _ThreadID | None = None
    delivery_mode: DeliveryMode | None = None
    enabled: StrictBool | None = None
    allow_encryption_downgrade: StrictBool | None = None
    confirm_auto_share: StrictBool = False

    @model_validator(mode="after")
    def validate_edit(self) -> Self:
        """Only the thread target may be explicitly cleared."""
        if any(getattr(self, key) is None for key in self.model_fields_set - {"target_thread_id"}):
            msg = "Only target_thread_id can be null."
            raise ValueError(msg)
        return self


class RuleCreate(RulePatch):
    """A new rule defaults to review rather than automatic delivery."""

    name: _Title
    source_kind: SourceKind
    source_match: SourceMatch = SourceMatch()
    target_room_id: _RoomID
    delivery_mode: DeliveryMode = DeliveryMode.QUEUE_FOR_REVIEW
    enabled: StrictBool = True
    allow_encryption_downgrade: StrictBool = False


@dataclass(frozen=True)
class DeliveryIntent:
    """The exact Matrix transaction boundary and frozen event to replay."""

    delivery_txn_id: str
    delivery_sender_id: str
    delivery_device_id: str
    delivery_wire_event_type: str
    delivery_frozen_payload_json: str
    delivery_started_at: float
    claimed_at: float


@dataclass(frozen=True)
class ShareItem:
    """One owner's queue item, with an internal delivery intent if claimed."""

    item_id: str
    owner_user_id: str
    title: str
    content_markdown: str
    source_kind: SourceKind
    source_room_id: str | None
    source_ref: str | None
    source_encrypted: bool
    status: ShareStatus
    downgrade_reason: str | None
    created_at: float
    updated_at: float
    expires_at: float
    target_room_id: str | None
    target_thread_id: str | None
    shared_event_id: str | None
    intent: DeliveryIntent | None
    revision: int

    def view(self, *, compact: bool = False) -> dict[str, object]:
        """Hide replay material from clients and expose only metadata in compact tool results."""
        if compact:
            return {
                "item_id": self.item_id,
                "source_kind": self.source_kind,
                "status": self.status,
                "expires_at": self.expires_at,
            }
        return {
            "item_id": self.item_id,
            "owner_user_id": self.owner_user_id,
            "title": self.title,
            "content_markdown": self.content_markdown,
            "source_kind": self.source_kind,
            "source_room_id": self.source_room_id,
            "source_ref": self.source_ref,
            "source_encrypted": self.source_encrypted,
            "status": self.status,
            "downgrade_reason": self.downgrade_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
            "target_room_id": self.target_room_id,
            "target_thread_id": self.target_thread_id,
            "shared_event_id": self.shared_event_id,
            "revision": self.revision,
        }

    def targets(self, target: ShareTarget) -> bool:
        """Idempotence includes the thread as well as the room."""
        return (self.target_room_id, self.target_thread_id) == (target.target_room_id, target.target_thread_id)


@dataclass(frozen=True)
class SharingRule:
    """An owner's standing rule, with server-issued consent."""

    rule_id: str
    owner_user_id: str
    name: str
    source_kind: SourceKind
    source_match: SourceMatch
    target_room_id: str
    target_thread_id: str | None
    delivery_mode: DeliveryMode
    enabled: bool
    consent_granted_at: float | None
    allow_encryption_downgrade: bool
    created_at: float
    updated_at: float

    def view(self) -> dict[str, object]:
        """Return the public rule representation."""
        return vars(self) | {"source_match": self.source_match.model_dump(mode="json")}


class SharingError(Exception):
    """Expected domain refusal, with a stable reason for clients."""

    code = "sharing_error"


class NotFoundError(SharingError):
    """No such record in this owner's scope."""

    code = "not_found"


class ConflictError(SharingError):
    """The current record no longer allows the requested operation."""

    code = "conflict"


class ForbiddenError(SharingError):
    """The human owner lacks authority for the operation."""

    code = "forbidden"


class EncryptionDowngradeRequiredError(ConflictError):
    """An explicit confirmation is needed to send to plaintext."""

    code = "encryption_downgrade_required"


class QuotaExceededError(SharingError):
    """The owner has reached the queue or rule quota."""

    code = "quota_exceeded"


class DeliveryUnavailableError(SharingError):
    """The live Matrix checks or delivery could not complete."""

    code = "delivery_unavailable"


class DefiniteDeliveryRefusalError(DeliveryUnavailableError):
    """The attempt is known not to have sent an event."""


class PossibleDuplicateError(ConflictError):
    """Matrix can no longer deduplicate an unconfirmed delivery."""

    code = "possible_duplicate"
