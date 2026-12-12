"""Canonical origin classification for inbound Matrix turns."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, cast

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
from mindroom.turn_restrictions import (
    UNATTENDED_TURN_RESTRICTIONS,
    TurnRestrictions,
    from_legacy_hook_source,
    parse_turn_restrictions,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "SenderKind",
    "TurnIntent",
    "TurnOrigin",
    "TurnTrust",
    "classify_turn_origin",
    "origin_from_dict",
    "origin_to_dict",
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

    # LEGACY_COMPAT: Silent schedule origins encoded quiet delivery in the source kind.
    # Legacy format: `source_kind="silent_scheduled"` without `silent` (Last legacy release: v2026.12.166).
    # Handling: Treat the legacy source kind as silent even without the unreleased explicit `silent` flag.
    # Coverage: tests/test_tool_job_silent_schedules.py::test_quiet_and_visible_results_stay_with_their_own_replies[True].
    def __post_init__(self) -> None:
        """Keep silent schedules quiet even in reconstructed origins that predate the flag."""
        if self.source_kind == SILENT_SCHEDULE_SOURCE_KIND:
            object.__setattr__(self, "silent", True)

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
        return self.transport_sender_id if self.acts_for_requester else self.acting_sender_id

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
        return self.may_answer_interactive_prompt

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


def origin_to_dict(origin: TurnOrigin) -> dict[str, object]:
    """Serialize exact hook origin without coupling the store to responses."""
    return {
        "transport_sender_id": origin.transport_sender_id,
        "requester_id": origin.requester_id,
        "sender_entity_name": origin.sender_entity_name,
        "requester_entity_name": origin.requester_entity_name,
        "sender_kind": origin.sender_kind.value,
        "requester_kind": origin.requester_kind.value,
        "intent": origin.intent.value,
        "source_kind": origin.source_kind,
        "trust": origin.trust.value,
        "acts_for_requester": origin.acts_for_requester,
        "automation_origin": origin.automation_origin,
        "silent": origin.silent,
        "restrictions": origin.restrictions.to_dict(),
    }


def origin_from_dict(
    stored: Mapping[str, object],
    *,
    legacy_hook_source: object = None,
    exact: bool = False,
) -> TurnOrigin:
    """Restore one exact hook origin from the durable snapshot."""
    intent = TurnIntent(cast("str", stored["intent"]))
    source_kind = cast("str", stored["source_kind"])
    automation_origin = raw_origin if isinstance(raw_origin := stored.get("automation_origin"), str) else None
    # LEGACY_COMPAT: Approval continuations with watch provenance only on the outer context.
    # Legacy format: `context_json.hook_source` when `origin.restrictions` is absent.
    # Last legacy release: v2026.12.80 is the newest native writer at implementation; replacement: unreleased.
    # Handling: restore legacy denials only; a new snapshot retains the exact bound scope of the paused turn.
    # Coverage: tests/test_event_journal_store.py::TestApprovalContinuations::test_continuation_restores_turn_restrictions.
    restrictions = (
        parse_turn_restrictions(stored["restrictions"], allow_none=True)
        if "restrictions" in stored
        else from_legacy_hook_source(legacy_hook_source if isinstance(legacy_hook_source, str) else None)
    )
    # A pre-upgrade pause bypasses current ingress. Reapply the unattended floor, not a derived policy.
    if not exact and (
        is_automation_source_kind(source_kind)
        or is_automation_source_kind(automation_origin)
        or intent in {TurnIntent.SCHEDULED_FIRE, TurnIntent.JOB_FOLLOW_UP}
    ):
        restrictions = TurnRestrictions.combine((restrictions, UNATTENDED_TURN_RESTRICTIONS))
    origin = TurnOrigin(
        transport_sender_id=cast("str", stored["transport_sender_id"]),
        requester_id=cast("str", stored["requester_id"]),
        sender_entity_name=cast("str | None", stored.get("sender_entity_name")),
        requester_entity_name=cast("str | None", stored.get("requester_entity_name")),
        sender_kind=SenderKind(cast("str", stored["sender_kind"])),
        requester_kind=SenderKind(cast("str", stored["requester_kind"])),
        intent=intent,
        source_kind=source_kind,
        trust=TurnTrust(cast("str", stored["trust"])),
        # LEGACY_COMPAT: Approval continuation origins without the acts-for-requester flag.
        # Legacy format: the stored origin of an approval continuation had no acts_for_requester key.
        # Last legacy release: every release before this change ships, v2026.11.87 the newest when written, stores
        #   origins without the flag; replacement: unreleased, the first release with this change stores it in every
        #   origin.
        # Handling: absence reads as False, so the speaker comes from the origin's intent alone, as it did for every
        #   continuation paused before contact turns let another sender's message run for an agent's owner.
        # Coverage: tests/test_event_journal_store.py::TestApprovalContinuations::test_continuation_origin_without_the_acts_for_requester_flag_loads_with_it_unset.
        acts_for_requester=stored.get("acts_for_requester") is True,
        silent=stored.get("silent") is True,  # TurnOrigin also restores the legacy silent-schedule default.
        automation_origin=automation_origin,
        restrictions=restrictions,
    )
    if exact and (
        origin_to_dict(origin) != stored
        or not all(
            isinstance(value, str) and value
            for value in (
                origin.requester_id,
                origin.transport_sender_id,
                origin.source_kind,
            )
        )
        or any(
            value is not None and not isinstance(value, str)
            for value in (
                origin.sender_entity_name,
                origin.requester_entity_name,
            )
        )
        or not isinstance(stored.get("acts_for_requester"), bool)
        or not isinstance(stored.get("silent"), bool)
    ):
        msg = "Invalid stored turn origin"
        raise ValueError(msg)
    return origin
