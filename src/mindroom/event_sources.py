"""Internal and plugin-extensible EventSource registry and emitter seam for reactive triggers."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal, Never, Protocol
from uuid import uuid4

from mindroom.config.triggers import EVENT_SOURCE_ID_PATTERN
from mindroom.logging_config import get_logger
from mindroom.matrix.reserved_content import MINDROOM_RESERVED_PREFIXES, validate_plugin_content_keys
from mindroom.matrix_identifiers import is_concrete_matrix_user_id, storable_text

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.models import ReactiveTriggerRecord, TriggerEvent

__all__ = [
    "EventSource",
    "EventSourceAccessDenial",
    "EventSourceContext",
    "EventSourceDeliveryReceipt",
    "EventSourceDeliveryReceipts",
    "EventSourceDeliveryState",
    "EventSourceDescriptor",
    "EventSourceEmitter",
    "EventSourceFiringStatus",
    "EventSourceInactiveError",
    "EventSourceNoticeError",
    "EventSourceNoticeErrorReason",
    "EventSourceNoticeReceipt",
    "EventSourceNoticeState",
    "EventSourceReceiptReadError",
    "EventSourceRegistry",
    "ExternalBindingValue",
    "ExternalMatchValue",
    "ValidatedSubscription",
    "delivery_pause_reason",
    "event_source_hook_source",
    "github_pr_hook_source",
    "normalize_receipt_filters",
    "safe_describe_event_source",
]

logger = get_logger(__name__)

_RESERVED_BUILTIN_SOURCE_IDS: frozenset[str] = frozenset({"slack"})

_EVENT_SOURCE_HOOK_PREFIX = "event_source:"
_GITHUB_PR_WATCH_HOOK_PREFIX = "github_pr:"

type ExternalMatchValue = str | bool | int | list[str]
type ExternalBindingValue = str | bool | int
EventSourceDeliveryState = Literal["pending", "delivered", "not_delivered"]
EventSourceFiringStatus = Literal["pending", "claimed", "delivered", "triaged_no", "failed", "skipped"]

EventSourceNoticeState = Literal["pending", "delivered", "unknown"]
EventSourceNoticeErrorReason = Literal[
    "owner_not_human",
    "owner_not_joined",
    "payload_conflict",
    "poster_unavailable",
    "pinned_sender_unavailable",
    "room_state_unreadable",
    "store_unavailable",
    "send_failed",
]


def event_source_hook_source(source_id: str) -> str:
    """Return the canonical ``hook_source`` provenance string for a reactive external event source."""
    return f"{_EVENT_SOURCE_HOOK_PREFIX}{source_id}"


def github_pr_hook_source(webhook_source_id: str | None) -> str:
    """Return the provenance for a PR watch firing, including poll-only watches."""
    return f"{_GITHUB_PR_WATCH_HOOK_PREFIX}{webhook_source_id or 'poll'}"


class EventSourceInactiveError(RuntimeError):
    """Raised when an EventSourceEmitter's registration was replaced or removed."""


class EventSourceReceiptReadError(RuntimeError):
    """Raised when the delivery receipt ledger cannot be read."""


class EventSourceNoticeError(RuntimeError):
    """A notice refusal or an operational failure, with a machine-readable reason and retry hint."""

    def __init__(self, reason: EventSourceNoticeErrorReason, *, retry: bool) -> None:
        """Set the reason and whether retrying the same notice may succeed."""
        self.reason = reason
        self.retry = retry
        super().__init__(f"Event source notice: {reason}")


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSourceNoticeReceipt:
    """Payload-free ledger state for one notice identity; unknown is not proof of non-delivery."""

    source_id: str
    room_id: str
    event_id: str
    state: EventSourceNoticeState
    matrix_event_id: str | None
    created_at: float | None
    updated_at: float | None
    retention_seconds: int


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSourceDeliveryReceipt:
    """Delivery state of a retained firing, without its payload or trigger configuration."""

    trigger_id: str
    room_id: str
    event_id: str
    dedupe_key: str
    state: EventSourceDeliveryState
    firing_status: EventSourceFiringStatus
    matrix_event_id: str | None
    created_at: float
    updated_at: float


@dataclass(frozen=True, slots=True, kw_only=True)
class EventSourceDeliveryReceipts:
    """All retained receipts matching an owner-scoped lookup for one source."""

    source_id: str
    outcome: Literal["found", "unknown"]
    receipts: tuple[EventSourceDeliveryReceipt, ...]
    retention_seconds: int


class _EventSourceEmitHandler(Protocol):
    """Async fan-out callback implemented by ReactiveTriggerService._emit_event."""

    async def __call__(
        self,
        source_id: str,
        event: TriggerEvent,
        *,
        owner_user_ids: Collection[str] | None = None,
        audience: object = None,
        dedupe_key: str | None = None,
    ) -> int:
        """Fan out one normalized event for source_id and return newly enqueued firing count."""
        ...


class _EventSourceReceiptHandler(Protocol):
    async def __call__(
        self,
        source_id: str,
        *,
        owner_user_id: str,
        event_id: str | None,
        dedupe_key: str | None,
        trigger_id: str | None,
        room_id: str | None,
    ) -> EventSourceDeliveryReceipts: ...


class _EventSourceNoticeHandler(Protocol):
    async def __call__(
        self,
        emitter: EventSourceEmitter,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
        text: str,
        thread_id: str | None,
        content: Mapping[str, object],
    ) -> str: ...


class _EventSourceNoticeReceiptHandler(Protocol):
    async def __call__(
        self,
        emitter: EventSourceEmitter,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
    ) -> EventSourceNoticeReceipt: ...


def _notice_scope(owner_user_id: str, room_id: str, event_id: str) -> tuple[str, str, str]:
    owner = _receipt_arg(owner_user_id, "owner_user_id")
    if not is_concrete_matrix_user_id(owner) or storable_text(owner) is None:
        msg = "owner_user_id must be a Matrix user ID"
        raise ValueError(msg)
    room = _receipt_arg(room_id, "room_id")
    event = _receipt_arg(event_id, "event_id")
    if storable_text(room) is None or storable_text(event) is None:
        msg = "room_id and event_id must be valid UTF-8 text"
        raise ValueError(msg)
    return owner, room, event


def _notice_content(content: Mapping[str, object] | None) -> dict[str, object]:
    if content is not None and not isinstance(content, Mapping):
        msg = "content must be a JSON mapping"
        raise ValueError(msg)
    extra = validate_plugin_content_keys(content, disallowed_prefixes=MINDROOM_RESERVED_PREFIXES)
    try:
        # Take a detached snapshot before the first await, including nested objects.
        encoded = json.dumps(extra, allow_nan=False, ensure_ascii=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        msg = "content must be a strict JSON mapping"
        raise ValueError(msg) from exc
    return json.loads(encoded, parse_int=_notice_integer, parse_float=_reject_notice_float)


def _notice_integer(raw: str) -> int:
    value = int(raw)
    if not -(2**53 - 1) <= value <= 2**53 - 1:
        msg = "content integers must fit the Matrix canonical JSON range"
        raise ValueError(msg)
    return value


def _reject_notice_float(_raw: str) -> Never:
    msg = "content numbers must be integers in Matrix canonical JSON"
    raise ValueError(msg)


def _receipt_arg(value: str, name: str) -> str:
    if not isinstance(value, str) or not (stripped := value.strip()):
        msg = f"{name} must be a non-empty string"
        raise ValueError(msg)
    return stripped


def normalize_receipt_filters(
    *,
    event_id: str | None,
    dedupe_key: str | None,
    trigger_id: str | None,
    room_id: str | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Strip supplied filters, requiring nonblank strings and an event ID or dedupe key."""
    if event_id is None and dedupe_key is None:
        msg = "At least one of event_id or dedupe_key is required"
        raise ValueError(msg)
    return (
        _receipt_arg(event_id, "event_id") if event_id is not None else None,
        _receipt_arg(dedupe_key, "dedupe_key") if dedupe_key is not None else None,
        _receipt_arg(trigger_id, "trigger_id") if trigger_id is not None else None,
        _receipt_arg(room_id, "room_id") if room_id is not None else None,
    )


@dataclass(frozen=True, slots=True)
class ValidatedSubscription:
    """Normalized kind, match filters, and immutable server-owned binding returned by validate_subscription."""

    kind: str
    match: dict[str, ExternalMatchValue] = field(default_factory=dict)
    binding: dict[str, ExternalBindingValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EventSourceAccessDenial:
    """Access-check denial returned by ``EventSource.check_delivery_access``."""

    reason: str
    retry: bool = False


@dataclass(frozen=True, slots=True)
class EventSourceContext:
    """Runtime context supplied to EventSource discovery, validation, and access-check hooks."""

    owner_user_id: str
    config: Config
    runtime_paths: RuntimePaths
    target_room_id: str | None = None
    target_agent: str | None = None
    target_room_state: RoomStateSnapshot | None = None
    calling_room_state: RoomStateSnapshot | None = None
    client: nio.AsyncClient | None = None
    credentials_manager: CredentialsManager | None = None


class EventSource:
    """Base class for built-in and plugin-registered reactive trigger event sources."""

    source_id: str = ""
    description: str = ""
    allowed_kinds: tuple[str, ...] = ()
    match_fields: tuple[str, ...] = ()
    example: str | None = None
    default_once: bool = True
    default_new_thread: bool = False
    default_thread_key_from_event: bool = False
    default_reopen_on_fire: bool = False
    private_room_only: bool = False
    denied_capabilities: frozenset[str] = frozenset()
    default_max_fires_per_hour: int | None = None

    async def describe_for_user(self, ctx: EventSourceContext) -> EventSourceDescriptor | None:
        """Return user-facing metadata for ctx.owner_user_id, or None when hidden/unavailable."""
        del ctx
        values: dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(EventSourceDescriptor)}
        values["description"] = self.description or f"Event source {self.source_id!r}"
        values["allowed_kinds"] = tuple(self.allowed_kinds)
        values["match_fields"] = tuple(self.match_fields)
        return EventSourceDescriptor(**values)

    async def validate_subscription(
        self,
        ctx: EventSourceContext,
        *,
        kind: str,
        match: Mapping[str, ExternalMatchValue],
        existing_binding: Mapping[str, ExternalBindingValue] | None = None,
    ) -> ValidatedSubscription:
        """Validate and normalize kind/match, preserving any existing server-owned binding."""
        del ctx
        stripped_kind = kind.strip()
        if not stripped_kind:
            msg = "Event kind must not be empty"
            raise ValueError(msg)
        if self.allowed_kinds and stripped_kind not in self.allowed_kinds:
            msg = f"Event kind {stripped_kind!r} is not allowed for event source {self.source_id!r}"
            raise ValueError(msg)
        from mindroom.reactive_triggers.models import ExternalEventSourceSpec  # noqa: PLC0415

        normalized = ExternalEventSourceSpec(source_id=self.source_id, kind=stripped_kind, match=dict(match))
        return ValidatedSubscription(
            kind=normalized.kind,
            match=normalized.match,
            binding=dict(existing_binding) if existing_binding is not None else {},
        )

    def dry_run_audience(self, rule: ReactiveTriggerRecord) -> object:
        """Return a synthetic ephemeral audience for dry-run `test`, or None by default."""
        del rule
        return None

    def matches_rule(
        self,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent,
        *,
        audience: object = None,
        has_thread_binding: bool = False,
    ) -> bool:
        """Return whether event matches rule; defaults to structured external_event matching."""
        from mindroom.reactive_triggers.matching import matches_external_event  # noqa: PLC0415
        from mindroom.reactive_triggers.models import ExternalEventSourceSpec  # noqa: PLC0415

        del audience, has_thread_binding
        return isinstance(rule.source, ExternalEventSourceSpec) and matches_external_event(rule.source, event)

    async def check_delivery_access(
        self,
        ctx: EventSourceContext,
        *,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent | None = None,
    ) -> EventSourceAccessDenial | None:
        """Recheck live delivery access before triage/dispatch and for paused_reason reporting."""
        del ctx, rule, event
        return None

    async def check_history_access(
        self,
        ctx: EventSourceContext,
        *,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent | None = None,
    ) -> bool:
        """Return whether the caller in ctx may inspect firing payloads for rule."""
        del ctx, rule, event
        return True


@dataclass(frozen=True, slots=True)
class EventSourceDescriptor:
    """User-facing metadata and subscription defaults for a registered EventSource."""

    source_id: str
    description: str
    allowed_kinds: tuple[str, ...] = EventSource.allowed_kinds
    match_fields: tuple[str, ...] = EventSource.match_fields
    example: str | None = EventSource.example
    default_once: bool = EventSource.default_once
    default_new_thread: bool = EventSource.default_new_thread
    default_thread_key_from_event: bool = EventSource.default_thread_key_from_event
    default_reopen_on_fire: bool = EventSource.default_reopen_on_fire
    private_room_only: bool = EventSource.private_room_only
    default_max_fires_per_hour: int | None = EventSource.default_max_fires_per_hour

    def __post_init__(self) -> None:
        """Validate descriptor bounds."""
        limit = self.default_max_fires_per_hour
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            msg = "default_max_fires_per_hour must be an integer >= 1 when set"
            raise ValueError(msg)


async def delivery_pause_reason(
    source: EventSource,
    ctx: EventSourceContext,
    rule: ReactiveTriggerRecord,
) -> str | None:
    """Return a trigger's current delivery pause reason, isolating plugin hook errors."""
    try:
        denial = await source.check_delivery_access(ctx, rule=rule, event=None)
    except Exception:
        logger.warning(
            "Event source check_delivery_access failed",
            source_id=source.source_id,
            trigger_id=rule.trigger_id,
            exc_info=True,
        )
        return "source_error"
    return denial.reason if denial is not None else None


async def safe_describe_event_source(
    source: EventSource,
    ctx: EventSourceContext,
) -> EventSourceDescriptor | None:
    """Return an EventSourceDescriptor for the caller, isolating plugin hook errors."""
    try:
        return await source.describe_for_user(ctx)
    except Exception:
        logger.warning("Event source describe_for_user failed", source_id=source.source_id, exc_info=True)
        return None


@dataclass(frozen=True, slots=True)
class EventSourceEmitter:
    """Token-fenced emitter handle that stamps source_type and source_id on emitted events."""

    source_id: str
    token: str = field(repr=False)
    _registry: EventSourceRegistry = field(repr=False)

    async def emit(
        self,
        *,
        kind: str,
        event_id: str,
        text: str | None = None,
        title: str | None = None,
        summary: str | None = None,
        actor: str | None = None,
        thread_key: str | None = None,
        data: Mapping[str, Any] | None = None,
        timestamp: float | None = None,
        owner_user_ids: Collection[str] | None = None,
        audience: object = None,
        dedupe_key: str | None = None,
    ) -> int:
        """Emit one normalized event stamped with this emitter's source_id, failing closed once inactive."""
        self._require_active()
        stripped_kind = kind.strip()
        stripped_event_id = event_id.strip()
        if not stripped_kind or not stripped_event_id:
            msg = "Event kind and event_id must be non-empty strings"
            raise ValueError(msg)
        from mindroom.reactive_triggers.models import TriggerEvent  # noqa: PLC0415

        event = TriggerEvent(
            source_type="external_event",
            source_id=self.source_id,
            kind=stripped_kind,
            event_id=stripped_event_id,
            timestamp=time.time() if timestamp is None else timestamp,
            actor=actor,
            title=title,
            summary=summary,
            text=text,
            thread_key=thread_key,
            data=dict(data) if data is not None else {},
        )
        return await self._registry._emit_handler(
            self.source_id,
            event,
            owner_user_ids=owner_user_ids,
            audience=audience,
            dedupe_key=dedupe_key,
        )

    async def delivery_receipts(
        self,
        *,
        owner_user_id: str,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        trigger_id: str | None = None,
        room_id: str | None = None,
    ) -> EventSourceDeliveryReceipts:
        """Look up all retained receipts for an owner, matching every supplied filter."""
        self._require_active()
        owner = _receipt_arg(owner_user_id, "owner_user_id")
        event_id, dedupe_key, trigger_id, room_id = normalize_receipt_filters(
            event_id=event_id,
            dedupe_key=dedupe_key,
            trigger_id=trigger_id,
            room_id=room_id,
        )
        handler = self._registry._receipt_handler
        if handler is None:
            msg = "Event source delivery receipt handler is unavailable"
            raise EventSourceReceiptReadError(msg)
        result = await handler(
            self.source_id,
            owner_user_id=owner,
            event_id=event_id,
            dedupe_key=dedupe_key,
            trigger_id=trigger_id,
            room_id=room_id,
        )
        self._require_active()
        return result

    async def deliver_notice(
        self,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
        text: str,
        thread_id: str | None = None,
        content: Mapping[str, object] | None = None,
    ) -> str:
        """Deliver a neutral, idempotent room notice for a plugin-authorized owner and return its Matrix event ID."""
        self._require_active()
        owner, room, event = _notice_scope(owner_user_id, room_id, event_id)
        _receipt_arg(text, "text")
        if storable_text(text) is None:
            msg = "text must be valid UTF-8 text"
            raise ValueError(msg)
        if thread_id is not None:
            thread_id = _receipt_arg(thread_id, "thread_id")
            if (
                not thread_id.startswith("$")
                or len(thread_id) == 1
                or storable_text(thread_id) is None
                or any(char.isspace() for char in thread_id)
            ):
                msg = "thread_id must be a Matrix event ID"
                raise ValueError(msg)
        extra = _notice_content(content)
        handler = self._registry._notice_handler
        if handler is None:
            raise EventSourceNoticeError("store_unavailable", retry=True)  # noqa: EM101 - Reason code, not a message.
        result = await handler(
            self,
            owner_user_id=owner,
            room_id=room,
            event_id=event,
            text=text,
            thread_id=thread_id,
            content=extra,
        )
        self._require_active()
        return result

    async def notice_receipt(
        self,
        *,
        owner_user_id: str,
        room_id: str,
        event_id: str,
    ) -> EventSourceNoticeReceipt:
        """Look up one retained notice for this source, owner and room, without reading Matrix."""
        self._require_active()
        owner, room, event = _notice_scope(owner_user_id, room_id, event_id)
        handler = self._registry._notice_receipt_handler
        if handler is None:
            msg = "Event source notice receipt handler is unavailable"
            raise EventSourceReceiptReadError(msg)
        result = await handler(self, owner_user_id=owner, room_id=room, event_id=event)
        self._require_active()
        return result

    def _is_active(self) -> bool:
        return self._registry._active_registration(self.source_id, self.token) is not None

    def _require_active(self) -> _RegisteredEventSource:
        registration = self._registry._active_registration(self.source_id, self.token)
        if registration is None:
            msg = f"Event source {self.source_id!r} emitter is no longer active"
            raise EventSourceInactiveError(msg)
        return registration


@dataclass(frozen=True, slots=True)
class _RegisteredEventSource:
    source: EventSource
    owner_plugin: str | None
    emitter: EventSourceEmitter


class EventSourceRegistry:
    """Reload-safe, token-fenced registry of built-in and plugin-owned EventSources."""

    def __init__(
        self,
        config_provider: Callable[[], Config],
        emit_handler: _EventSourceEmitHandler,
        receipt_handler: _EventSourceReceiptHandler | None = None,
        *,
        notice_handler: _EventSourceNoticeHandler | None = None,
        notice_receipt_handler: _EventSourceNoticeReceiptHandler | None = None,
    ) -> None:
        self._config_provider = config_provider
        self._emit_handler = emit_handler
        self._receipt_handler = receipt_handler
        self._notice_handler = notice_handler
        self._notice_receipt_handler = notice_receipt_handler
        self._lock = threading.RLock()
        self._entries: dict[str, _RegisteredEventSource] = {}

    def register(self, source: EventSource, *, owner_plugin: str | None = None) -> EventSourceEmitter:
        """Register an EventSource with namespace/collision checks and atomic same-plugin hot-reload replacement."""
        source_id = source.source_id
        if not isinstance(source_id, str) or EVENT_SOURCE_ID_PATTERN.fullmatch(source_id) is None:
            msg = f"Invalid event source_id {source_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$"
            raise ValueError(msg)
        if owner_plugin is not None:
            if not owner_plugin or owner_plugin != owner_plugin.strip():
                msg = f"Invalid owner_plugin {owner_plugin!r}"
                raise ValueError(msg)
            if source_id != owner_plugin and not source_id.startswith((f"{owner_plugin}_", f"{owner_plugin}-")):
                msg = (
                    f"Plugin {owner_plugin!r} event source_id {source_id!r} must equal {owner_plugin!r} "
                    f"or start with '{owner_plugin}_' or '{owner_plugin}-'"
                )
                raise ValueError(msg)
            if source_id in _RESERVED_BUILTIN_SOURCE_IDS:
                msg = f"Event source {source_id!r} collides with a reserved built-in event source"
                raise ValueError(msg)

        with self._lock:
            if source_id in self._config_provider().triggers.event_sources:
                msg = f"Event source {source_id!r} collides with a YAML-configured external event source"
                raise ValueError(msg)
            existing = self._entries.get(source_id)
            if existing is not None and not (owner_plugin is not None and existing.owner_plugin == owner_plugin):
                owner = f"plugin {existing.owner_plugin!r}" if existing.owner_plugin is not None else "built-in"
                msg = f"Event source {source_id!r} is already registered by {owner}"
                raise ValueError(msg)
            emitter = EventSourceEmitter(source_id=source_id, token=uuid4().hex, _registry=self)
            self._entries[source_id] = _RegisteredEventSource(source, owner_plugin, emitter)
            return emitter

    def unregister(self, source_id: str, token: str) -> bool:
        """Unregister source_id only if token still matches the active registration."""
        with self._lock:
            entry = self._entries.get(source_id)
            if entry is None or entry.emitter.token != token:
                return False
            del self._entries[source_id]
            return True

    def get(self, source_id: str) -> EventSource | None:
        """Return the registered EventSource for source_id, or None."""
        with self._lock:
            entry = self._entries.get(source_id)
            return entry.source if entry is not None else None

    def for_rule(self, rule: ReactiveTriggerRecord) -> EventSource | None:
        """Return the registered EventSource for a registered external_event rule, or None."""
        from mindroom.reactive_triggers.models import ExternalEventSourceSpec  # noqa: PLC0415

        if isinstance(rule.source, ExternalEventSourceSpec) and rule.source.is_registered:
            return self.get(rule.source.source_id)
        return None

    def all(self) -> tuple[EventSource, ...]:
        """Return all currently registered EventSources sorted by source_id."""
        with self._lock:
            return tuple(self._entries[key].source for key in sorted(self._entries))

    def emitter_for_plugin(self, plugin_name: str, source_id: str) -> EventSourceEmitter | None:
        """Return the active EventSourceEmitter when source_id is currently registered by plugin_name."""
        with self._lock:
            entry = self._entries.get(source_id)
            return entry.emitter if entry is not None and entry.owner_plugin == plugin_name else None

    def _active_registration(self, source_id: str, token: str) -> _RegisteredEventSource | None:
        """Return the source and its owning plugin only for the active emitter token."""
        with self._lock:
            entry = self._entries.get(source_id)
            return entry if entry is not None and entry.emitter.token == token else None
