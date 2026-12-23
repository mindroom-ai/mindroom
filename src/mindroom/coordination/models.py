"""Records and event matching for coordination."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import JsonValue  # noqa: TC002 - TypeAdapter resolves annotations at runtime.

_BAD_TEXT = re.compile(r"[\x00\ud800-\udfff]")

OWNER = "owner"
SYSTEM = "system"
MEMBER_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ScopeStatus(StrEnum):
    """Whether a scope accepts new work."""

    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"


class MemberRole(StrEnum):
    """The owner or a worker in a scope."""

    OWNER = "owner"
    WORKER = "worker"


class MemberStatus(StrEnum):
    """The state of a member between and during turns."""

    IDLE = "idle"
    QUEUED = "queued"
    RUNNING = "running"
    PARKED = "parked"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CoordEventKind(StrEnum):
    """A message or a notification in the scope log."""

    MESSAGE = "message"
    STATE_CHANGED = "state_changed"
    MEMBER_FINISHED = "member_finished"
    MEMBER_FAILED = "member_failed"
    MEMBER_CANCELLED = "member_cancelled"
    APPROVAL_NEEDED = "approval_needed"
    TIMER_FIRED = "timer_fired"
    SCOPE_QUIESCENT = "scope_quiescent"
    SCOPE_CLOSED = "scope_closed"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ConditionKind(StrEnum):
    """The event property a subscription tests."""

    DIRECT = "direct"
    MESSAGE = "message"
    TOPIC = "topic"
    FINISHED = "finished"
    STATE = "state"
    ANY = "any"


@dataclass(frozen=True)
class WakeCondition:
    """One reason to wake a parked member."""

    kind: ConditionKind
    value: str = ""

    def __post_init__(self) -> None:
        """Reject malformed conditions."""
        takes_value = self.kind in (ConditionKind.TOPIC, ConditionKind.FINISHED, ConditionKind.STATE)
        if (
            not isinstance(self.kind, ConditionKind)
            or takes_value != bool(self.value)
            or self.value != self.value.strip()
            or (self.kind == ConditionKind.FINISHED and self.value != "*" and not MEMBER_NAME.fullmatch(self.value))
        ):
            msg = f"Invalid wake condition: {self}"
            raise ValueError(msg)

    @classmethod
    def parse(cls, text: str) -> WakeCondition:
        """Parse a condition such as 'direct' or 'finished:worker'."""
        kind, sep, value = text.partition(":")
        if sep and not value:
            msg = f"Invalid wake condition: {text}"
            raise ValueError(msg)
        return cls(ConditionKind("message" if kind == "broadcast" else kind), value)

    def __str__(self) -> str:
        """Return the canonical condition text."""
        return f"{self.kind}:{self.value}" if self.value else str(self.kind)


@dataclass(frozen=True)
class CoordScope:
    """A scope and its turn ceilings."""

    scope_id: str
    owner_agent: str
    recipient: str
    authority: dict[str, JsonValue]
    room_id: str
    thread_id: str | None
    requester_user_id: str
    silent: bool
    title: str
    status: ScopeStatus
    max_cost_usd: float | None
    spent_cost_usd: float
    max_total_wakes: int
    total_wakes: int
    max_wakes_per_member: int
    max_ping_pong_turns: int
    quiescence_notified_seq: int
    created_at: str
    updated_at: str
    closed_at: str | None
    source_event_id: str | None


@dataclass(frozen=True)
class CoordMember:
    """The durable state of one member."""

    scope_id: str
    member_name: str
    subagent_id: str | None
    agent_name: str
    request: dict[str, JsonValue]
    role: MemberRole
    status: MemberStatus
    generation: int
    active_activation_id: str | None
    settling_activation_id: str | None
    wake_count: int
    spent_cost_usd: float
    max_cost_usd: float | None
    last_wake_sender: str | None
    ping_pong_streak: int
    last_summary: str | None
    last_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class CoordEvent:
    """An immutable entry in the scope log."""

    scope_id: str
    seq: int
    event_kind: CoordEventKind
    sender: str
    recipients: tuple[str, ...]
    topic: str | None
    body: str
    payload: dict[str, JsonValue]
    activation_id: str | None
    created_at: str


@dataclass(frozen=True)
class WakeClaim:
    """A queued turn that may be dispatched once the previous turn settles."""

    scope_id: str
    member_name: str
    activation_id: str
    generation: int


@dataclass(frozen=True)
class WakeDenied:
    """A ceiling that prevented a wake."""

    member_name: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class Effects:
    """Work for the caller to handle after the transaction commits."""

    wakes: tuple[WakeClaim, ...] = ()
    denied_wakes: tuple[WakeDenied, ...] = ()
    calls_owner: bool = False


@dataclass(frozen=True)
class SendResult(Effects):
    """The event committed by a send."""

    event: CoordEvent


@dataclass(frozen=True)
class ParkResult(Effects):
    """A new subscription or the next page of unread events."""

    parked: bool
    generation: int
    unread_events: tuple[CoordEvent, ...] = ()


@dataclass(frozen=True)
class StateEntry:
    """The current version of a shared value."""

    scope_id: str
    state_key: str
    value: JsonValue
    version: int
    updated_by: str
    updated_at: str


@dataclass(frozen=True)
class StateWriteResult(Effects):
    """Whether the expected version matched and the value was saved."""

    saved: bool
    conflict: bool
    version: int


class CoordinationError(ValueError):
    """An operation could not be applied in this scope."""


class BudgetExhaustedError(CoordinationError):
    """A ceiling prevents the first turn from starting."""


class DispatchNotReadyError(RuntimeError):
    """The host is not ready to deliver this activation yet."""


class ScopeClosedError(CoordinationError):
    """The scope no longer accepts mutations."""


class MemberNotFoundError(CoordinationError):
    """There is no member by this name."""


class StaleActivationError(CoordinationError):
    """The turn no longer has permission to act."""


_LIFECYCLE = {CoordEventKind.MEMBER_FINISHED, CoordEventKind.MEMBER_FAILED, CoordEventKind.MEMBER_CANCELLED}


def visible(event: CoordEvent, member: str) -> bool:
    """Whether an event is part of a member's inbox."""
    return event.sender != member and (
        member in event.recipients
        or "*" in event.recipients
        or event.event_kind in _LIFECYCLE
        or event.event_kind == CoordEventKind.STATE_CHANGED
    )


def wakes(conditions: tuple[WakeCondition, ...], event: CoordEvent, member: str) -> bool:
    """Whether this visible event ends the member's wait."""
    if not visible(event, member):
        return False
    kind = event.event_kind
    if kind == CoordEventKind.TIMER_FIRED:
        return True
    return any(
        {
            ConditionKind.ANY: True,
            ConditionKind.DIRECT: kind == CoordEventKind.MESSAGE and member in event.recipients,
            ConditionKind.MESSAGE: kind == CoordEventKind.MESSAGE,
            ConditionKind.TOPIC: event.topic == condition.value,
            ConditionKind.FINISHED: kind in _LIFECYCLE and condition.value in ("*", event.sender),
            ConditionKind.STATE: kind == CoordEventKind.STATE_CHANGED
            and condition.value in ("*", event.payload.get("key")),
        }[condition.kind]
        for condition in conditions
    )


def addressed_to(event: CoordEvent, member: str) -> bool:
    """Whether this is a peer message explicitly addressed to the member."""
    return event.event_kind == CoordEventKind.MESSAGE and member in event.recipients and event.sender != member


def calls_owner(event: CoordEvent) -> bool:
    """Whether the host should arrange an owner follow-up."""
    return addressed_to(event, OWNER) or event.event_kind in (
        CoordEventKind.SCOPE_QUIESCENT,
        CoordEventKind.BUDGET_EXHAUSTED,
    )


def clean_text[T: (str, str | None)](value: T) -> T:
    """Replace characters that cannot be written as text on both backends."""
    return value if value is None else _BAD_TEXT.sub("\ufffd", value)


def clean_json(value: JsonValue) -> JsonValue:
    """Clean text within a JSON value before writing it."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    if isinstance(value, dict):
        return {clean_text(key): clean_json(item) for key, item in value.items()}
    return value
