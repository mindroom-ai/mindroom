"""Canonical origin classification for inbound Matrix turns."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    HOOK_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    is_automation_source_kind,
)
from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "SenderKind",
    "TurnIntent",
    "TurnOrigin",
    "TurnTrust",
    "classify_turn_origin",
    "original_sender_for_router_relay",
    "requester_id_from_trusted_original_sender",
]


class SenderKind(StrEnum):
    """Transport-level sender category for one inbound turn."""

    USER = "user"
    MANAGED_ENTITY = "managed_entity"


class TurnIntent(StrEnum):
    """Semantic intent of one inbound turn after trusted metadata is normalized."""

    USER_MESSAGE = "user_message"
    MANAGED_MESSAGE = "managed_message"
    ROUTER_HANDOFF = "router_handoff"
    ROUTER_NOTICE = "router_notice"
    SCHEDULED_FIRE = "scheduled_fire"
    EXTERNAL_TRIGGER = EXTERNAL_TRIGGER_SOURCE_KIND
    HOOK_MESSAGE = "hook_message"
    HOOK_DISPATCH = HOOK_DISPATCH_SOURCE_KIND
    TRUSTED_INTERNAL_RELAY = TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    # A new reply about background jobs that ended and that no reply collected.
    JOB_FOLLOW_UP = "job_follow_up"


class TurnTrust(StrEnum):
    """How much dispatch policy may trust one turn's internal metadata."""

    EXTERNAL = "external"
    TRUSTED_INTERNAL = "trusted_internal"
    TRUSTED_USER_RELAY = "trusted_user_relay"


@dataclass(frozen=True, slots=True)
class TurnOrigin:
    """Single source of truth for dispatch policy about where a turn came from."""

    transport_sender_id: str
    requester_id: str
    sender_entity_name: str | None
    requester_entity_name: str | None
    sender_kind: SenderKind
    requester_kind: SenderKind
    intent: TurnIntent
    source_kind: str
    trust: TurnTrust
    # Whether the sender's message runs for a requester other than itself, so the sender stays its author.
    acts_for_requester: bool = False
    automation_origin: str | None = None
    restrictions: TurnRestrictions = field(default_factory=TurnRestrictions)
    silent: bool = False
    # Verified presentation data, not a dispatch-policy input or a plugin constructor parameter.
    _handoff_author_id: str | None = field(default=None, kw_only=True, repr=False)
    # Matrix ingress verified this one direct physical author for the whole turn.
    _human_authored: bool = field(default=False, kw_only=True, repr=False)

    # LEGACY_COMPAT: Silent schedule origins encoded quiet delivery in the source kind.
    # Legacy format: `source_kind="silent_scheduled"` without `silent` (Last legacy release: v2026.12.166).
    # Handling: Treat the legacy source kind as silent even without the unreleased explicit `silent` flag.
    # Coverage: tests/test_tool_job_silent_schedules.py::test_quiet_and_visible_results_stay_with_their_own_replies[True].
    def __post_init__(self) -> None:
        """Keep silent schedules quiet even in reconstructed origins that predate the flag."""
        if self.source_kind == SILENT_SCHEDULE_SOURCE_KIND:
            object.__setattr__(self, "silent", True)

    def silent_reply_metadata(self, source: dict[str, str] | None) -> dict[str, str] | None:
        """Stamp replies only for silent wakes; visible automation attribution is for audits only."""
        return source if self.silent else None

    @property
    def may_dispatch_without_mention(self) -> bool:
        """Return whether this synthetic turn may bypass the managed-sender mention gate."""
        return self.intent in {
            TurnIntent.HOOK_DISPATCH,
            TurnIntent.EXTERNAL_TRIGGER,
            TurnIntent.ROUTER_HANDOFF,
            TurnIntent.SCHEDULED_FIRE,
        }

    @property
    def acting_sender_id(self) -> str | None:
        """Return the managed sender of a reply it wrote for this turn's human requester, if it is one."""
        if self.intent == TurnIntent.MANAGED_MESSAGE and self.requester_kind == SenderKind.USER:
            return self.transport_sender_id
        return None

    @property
    def speaker_id(self) -> str | None:
        """Return the sender the model reads as the message's author when that is not the requester."""
        return self._handoff_author_id or (
            self.transport_sender_id if self.acts_for_requester else self.acting_sender_id
        )

    @property
    def blocks_unmentioned_managed_sender(self) -> bool:
        """Return whether an unmentioned managed sender should be treated as chatter."""
        managed_sender = self.requester_kind == SenderKind.MANAGED_ENTITY or self.acting_sender_id is not None
        return managed_sender and not self.may_dispatch_without_mention

    @property
    def may_answer_interactive_prompt(self) -> bool:
        """Return whether a human-requested turn may answer an interactive prompt."""
        return self.requester_kind == SenderKind.USER and self.intent in {
            TurnIntent.USER_MESSAGE,
            TurnIntent.ROUTER_HANDOFF,
            TurnIntent.TRUSTED_INTERNAL_RELAY,
        }

    @property
    def active_human_requester_id(self) -> str | None:
        """Return the human requester this reply answers, including job follow-ups on their behalf."""
        if self.may_answer_interactive_prompt or (
            self.requester_kind == SenderKind.USER and self.intent is TurnIntent.JOB_FOLLOW_UP
        ):
            return self.requester_id
        return None

    @property
    def may_be_superseded_by_newer_requester_turn(self) -> bool:
        """Return whether replay guards may skip this turn when a newer requester prompt exists."""
        return self.automation_origin is None and self.may_answer_interactive_prompt

    @property
    def effective_automation_origin(self) -> str | None:
        """Return the trusted automation origin for this turn, including internal job follow-up turns."""
        if self.automation_origin is not None:
            return self.automation_origin
        if self.intent is TurnIntent.JOB_FOLLOW_UP:
            return TurnIntent.JOB_FOLLOW_UP.value
        return None


def classify_turn_origin(
    *,
    transport_sender_id: str,
    requester_id: str,
    sender_entity_name: str | None,
    requester_entity_name: str | None,
    source_kind: str,
    original_sender: str | None,
    trusted_user_relay: bool,
    acts_for_requester: bool = False,
    routed: bool = False,
    automation_origin: str | None = None,
    restrictions: TurnRestrictions | None = None,
    silent: bool = False,
    handoff_author_id: str | None = None,
) -> TurnOrigin:
    """Return the canonical origin policy for one inbound turn; `routed` marks one a room's steward routed."""
    sender_kind = SenderKind.MANAGED_ENTITY if sender_entity_name is not None else SenderKind.USER
    requester_kind = SenderKind.MANAGED_ENTITY if requester_entity_name is not None else SenderKind.USER
    trust = _turn_trust(
        sender_kind=sender_kind,
        original_sender=original_sender,
        trusted_user_relay=trusted_user_relay,
    )
    return TurnOrigin(
        transport_sender_id=transport_sender_id,
        requester_id=requester_id,
        sender_entity_name=sender_entity_name,
        requester_entity_name=requester_entity_name,
        sender_kind=sender_kind,
        requester_kind=requester_kind,
        intent=_turn_intent(
            routed=routed,
            sender_kind=sender_kind,
            source_kind=source_kind,
            trust=trust,
        ),
        source_kind=source_kind,
        trust=trust,
        acts_for_requester=acts_for_requester,
        automation_origin=(
            automation_origin
            if automation_origin is not None
            else (source_kind if is_automation_source_kind(source_kind) else None)
        ),
        restrictions=restrictions if restrictions is not None else TurnRestrictions(),
        silent=silent and sender_kind is SenderKind.MANAGED_ENTITY,
        _handoff_author_id=handoff_author_id,
    )


def original_sender_for_router_relay(
    *,
    requester_id: str,
    requester_entity_name: str | None,
    inherited_original_sender: str | None = None,
    inherited_original_sender_entity_name: str | None = None,
) -> str | None:
    """Return original-sender metadata for router-authored user relays."""
    if requester_entity_name is None:
        return requester_id
    if inherited_original_sender is not None and inherited_original_sender_entity_name is None:
        return inherited_original_sender
    return None


def requester_id_from_trusted_original_sender(
    *,
    original_sender: str | None,
    original_sender_entity_name: str | None,
    original_sender_is_access_checked: bool,
    source_kind: str | None,
) -> str | None:
    """Return trusted original-sender metadata that may act as the dispatch requester.

    A relayed human or configured bot account stays the requester, so access applies to it, not the relaying entity.
    """
    if not original_sender:
        return None
    if original_sender_is_access_checked:
        return original_sender
    if original_sender_entity_name is not None and source_kind in {SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND}:
        return original_sender
    return None


def _turn_trust(
    *,
    sender_kind: SenderKind,
    original_sender: str | None,
    trusted_user_relay: bool,
) -> TurnTrust:
    if trusted_user_relay and original_sender:
        return TurnTrust.TRUSTED_USER_RELAY
    if sender_kind == SenderKind.MANAGED_ENTITY:
        return TurnTrust.TRUSTED_INTERNAL
    return TurnTrust.EXTERNAL


def _turn_intent(
    *,
    routed: bool,
    sender_kind: SenderKind,
    source_kind: str,
    trust: TurnTrust,
) -> TurnIntent:
    intent: TurnIntent
    if trust == TurnTrust.TRUSTED_USER_RELAY:
        intent = TurnIntent.ROUTER_HANDOFF if routed else TurnIntent.TRUSTED_INTERNAL_RELAY
    elif source_kind in {SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND}:
        intent = TurnIntent.SCHEDULED_FIRE
    elif source_kind in {EXTERNAL_TRIGGER_SOURCE_KIND, REACTIVE_TRIGGER_SOURCE_KIND}:
        intent = TurnIntent.EXTERNAL_TRIGGER
    elif source_kind == HOOK_DISPATCH_SOURCE_KIND:
        intent = TurnIntent.HOOK_DISPATCH
    elif source_kind == HOOK_SOURCE_KIND:
        intent = TurnIntent.HOOK_MESSAGE
    elif routed:
        intent = TurnIntent.ROUTER_NOTICE
    elif source_kind == TRUSTED_INTERNAL_RELAY_SOURCE_KIND:
        intent = TurnIntent.TRUSTED_INTERNAL_RELAY
    elif sender_kind == SenderKind.MANAGED_ENTITY:
        intent = TurnIntent.MANAGED_MESSAGE
    else:
        intent = TurnIntent.USER_MESSAGE
    return intent
