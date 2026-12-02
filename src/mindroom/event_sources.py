"""Internal and plugin-extensible EventSource registry and emitter seam for reactive triggers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from mindroom.config.triggers import EVENT_SOURCE_ID_PATTERN
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.models import ReactiveTriggerRecord, TriggerEvent

logger = get_logger(__name__)

_RESERVED_BUILTIN_SOURCE_IDS: frozenset[str] = frozenset({"slack"})

_EVENT_SOURCE_HOOK_PREFIX = "event_source:"
_GITHUB_EVENT_SOURCE_HOOK_PREFIX = "event_source:github:"
_GITHUB_PR_WATCH_HOOK_PREFIX = "github_pr:"
# LEGACY_COMPAT: Turns emitted by legacy slack/watches.py carried `slack-watch/<watch_id>` hook sources.
# Legacy format: `hook_source` starting with `"slack-watch/"` on queued or resumed runs across upgrade.
# Last legacy release: v2026.11.651; replacement: `event_source:slack` on reactive trigger dispatches.
# Handling: Keep treating both `event_source:*` and `slack-watch/*` as watch-originated turns for mutation/write guards.
# Coverage: tests/slack/test_toolkit.py::test_writes_refused_during_watch_turn,
#   tests/test_event_source_seam.py::test_triggers_tool_registered_event_source_paused_test_history_and_watch_guard.
LEGACY_SLACK_WATCH_HOOK_PREFIX = "slack-watch/"

type ExternalMatchValue = str | bool | int | list[str]
type ExternalBindingValue = str | bool | int


def event_source_hook_source(source_id: str) -> str:
    """Return the canonical ``hook_source`` provenance string for a reactive external event source."""
    return f"{_EVENT_SOURCE_HOOK_PREFIX}{source_id}"


def github_pr_hook_source(webhook_source_id: str | None) -> str:
    """Return the provenance for a PR watch firing, including poll-only watches."""
    return f"{_GITHUB_PR_WATCH_HOOK_PREFIX}{webhook_source_id or 'poll'}"


def github_event_source_hook_source(source_id: str) -> str:
    """Stamp a YAML GitHub event source's kind and ID at delivery."""
    return f"{_GITHUB_EVENT_SOURCE_HOOK_PREFIX}{source_id}"


def github_event_source_id_from_hook_source(hook_source: str | None) -> str | None:
    """Extract the source ID only when delivery established GitHub provenance."""
    if hook_source and hook_source.startswith(_GITHUB_EVENT_SOURCE_HOOK_PREFIX):
        return hook_source.removeprefix(_GITHUB_EVENT_SOURCE_HOOK_PREFIX).strip() or None
    return None


def is_event_source_watch_turn(hook_source: str | None) -> bool:
    """Return whether ``hook_source`` marks an external event-source, Slack, or GitHub PR watch turn."""
    return hook_source is not None and hook_source.startswith(
        (_EVENT_SOURCE_HOOK_PREFIX, LEGACY_SLACK_WATCH_HOOK_PREFIX, _GITHUB_PR_WATCH_HOOK_PREFIX),
    )


def combine_watch_hook_sources(sources: Iterable[str | None]) -> str | None:
    """Keep the strictest watch restrictions when work from multiple turns is combined."""
    watches = dict.fromkeys(
        source for source in sources if isinstance(source, str) and is_event_source_watch_turn(source)
    )
    slack = event_source_hook_source("slack")
    for source in watches:
        if source == slack or source.startswith(LEGACY_SLACK_WATCH_HOOK_PREFIX):
            return source
    if len(watches) > 1:
        # Distinct non-Slack sources cannot safely inherit the GitHub watch_pr exception.
        return github_pr_hook_source(None)
    return next(iter(watches), None)


class EventSourceInactiveError(RuntimeError):
    """Raised when an EventSourceEmitter emits after its registration was replaced or removed."""


class _EventSourceEmitHandler(Protocol):
    """Async fan-out callback implemented by ReactiveTriggerService.emit_event."""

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
        if not self._registry._is_active_token(self.source_id, self.token):
            msg = f"Event source {self.source_id!r} emitter is no longer active"
            raise EventSourceInactiveError(msg)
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


@dataclass(frozen=True, slots=True)
class _RegisteredEventSource:
    source: EventSource
    owner_plugin: str | None
    emitter: EventSourceEmitter


class EventSourceRegistry:
    """Reload-safe, token-fenced registry of built-in and plugin-owned EventSources."""

    def __init__(self, config_provider: Callable[[], Config], emit_handler: _EventSourceEmitHandler) -> None:
        self._config_provider = config_provider
        self._emit_handler = emit_handler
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

    def _is_active_token(self, source_id: str, token: str) -> bool:
        """Return whether token still matches the active registration for source_id."""
        with self._lock:
            entry = self._entries.get(source_id)
            return entry is not None and entry.emitter.token == token
