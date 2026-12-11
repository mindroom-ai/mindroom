"""Deterministic matching and loop guards for reactive trigger events."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import regex

from mindroom.constants import SOURCE_KIND_KEY
from mindroom.contacts.turns import is_active_remote_agent_in_room
from mindroom.dispatch_source import EXTERNAL_TRIGGER_SOURCE_KIND, REACTIVE_TRIGGER_SOURCE_KIND
from mindroom.logging_config import get_logger
from mindroom.matrix_content_keys import MEMBER_NOTIFICATION_CONTENT_KEY
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_historical_managed_entity_id,
    is_human_requester_id,
)
from mindroom.turn_restrictions import authenticated_content_denials

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.models import (
        ExternalEventSourceSpec,
        RoomMessageSourceSpec,
        TriggerEvent,
    )
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "EVENT_SOURCE_NOTICE_KEY",
    "REACTIVE_TRIGGER_DEDUPE_KEY",
    "REACTIVE_TRIGGER_ID_KEY",
    "is_human_room_trigger_actor",
    "is_reactive_trigger_event_content",
    "lookup_data_key",
    "matches_external_event",
    "matches_room_message",
    "observed_room_message_denials",
]

logger = get_logger(__name__)

REACTIVE_TRIGGER_ID_KEY = "io.mindroom.reactive_trigger.id"
REACTIVE_TRIGGER_DEDUPE_KEY = "io.mindroom.reactive_trigger.dedupe_key"
EVENT_SOURCE_NOTICE_KEY = "io.mindroom.event_source.notice"
_EXTERNAL_TRIGGER_ID_KEY = "io.mindroom.external_trigger.id"
_MAX_PATTERN_SEARCH_CHARS = 4_096
_PATTERN_SEARCH_TIMEOUT_SECONDS = 0.05


def is_reactive_trigger_event_content(content: Mapping[str, object]) -> bool:
    """Recognize trigger output, EventSource notices, and member notifications that room watches must ignore."""
    if content.get(MEMBER_NOTIFICATION_CONTENT_KEY) is True:
        return True
    if content.get(SOURCE_KIND_KEY) in (REACTIVE_TRIGGER_SOURCE_KIND, EXTERNAL_TRIGGER_SOURCE_KIND):
        return True
    if content.get("msgtype") == "m.notice" and content.get(EVENT_SOURCE_NOTICE_KEY) is True:
        return True  # Like the trigger markers, this opt-out grants no authority to its sender.
    return REACTIVE_TRIGGER_ID_KEY in content or _EXTERNAL_TRIGGER_ID_KEY in content


def is_human_room_trigger_actor(
    actor: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None = None,
) -> bool:
    """Exclude current, retired, and admitted federated bots from human-only room watches."""
    if room_id is not None and is_active_remote_agent_in_room(config, runtime_paths, room_id, actor):
        return False
    is_human = is_human_requester_id(actor, config, runtime_paths)
    return is_human and not is_historical_managed_entity_id(actor, config, runtime_paths)


def observed_room_message_denials(
    sender: str,
    content: Mapping[str, object],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str | None = None,
) -> TurnRestrictions:
    """Authenticate restrictions from persisted bots and active federated counterparties, never scope or identity."""
    return authenticated_content_denials(
        sender,
        content,
        lambda user_id: (
            is_historical_managed_entity_id(user_id, config, runtime_paths)
            or (room_id is not None and is_active_remote_agent_in_room(config, runtime_paths, room_id, user_id))
        ),
    )


def matches_room_message(
    spec: RoomMessageSourceSpec,
    event: TriggerEvent,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether a normalized event matches a room_message source specification."""
    if event.source_type != "room_message" or event.room_id != spec.room_id:
        return False
    if spec.thread_id is not None and event.thread_id != spec.thread_id:
        return False
    if spec.senders and not _matches_configured_senders(
        spec.senders,
        event.actor,
        config=config,
        runtime_paths=runtime_paths,
    ):
        return False
    if spec.pattern is not None:
        return _matches_bounded_pattern(spec.pattern, event.text or "", room_id=spec.room_id)
    return True


def matches_external_event(spec: ExternalEventSourceSpec, event: TriggerEvent) -> bool:
    """Return whether a normalized event matches an external_event source specification."""
    if event.source_type != "external_event" or event.source_id != spec.source_id or event.kind != spec.kind:
        return False
    for key, expected in spec.match.items():
        actual = lookup_data_key(event.data, key)
        if isinstance(expected, list):
            if not isinstance(actual, str) or actual not in expected:
                return False
        elif type(actual) is not type(expected) or actual != expected:
            return False
    return True


def _matches_configured_senders(
    senders: list[str],
    actor: str | None,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether actor matches any configured sender or its equivalent bridge aliases."""
    if actor is None:
        return False
    actor_ids = {actor, *equivalent_requester_ids(actor, config, runtime_paths)}
    return any(
        sender in actor_ids or bool(actor_ids & equivalent_requester_ids(sender, config, runtime_paths))
        for sender in senders
    )


def _matches_bounded_pattern(pattern: str, text: str, *, room_id: str) -> bool:
    """Search a bounded text prefix using regex with an explicit timeout."""
    try:
        return (
            regex.search(
                pattern,
                text[:_MAX_PATTERN_SEARCH_CHARS],
                flags=regex.IGNORECASE,
                timeout=_PATTERN_SEARCH_TIMEOUT_SECONDS,
            )
            is not None
        )
    except TimeoutError:
        logger.warning(
            "Reactive trigger regex pattern timed out",
            room_id=room_id,
            pattern_length=len(pattern),
        )
        return False
    except regex.error:
        logger.warning(
            "Invalid reactive trigger regex pattern during matching",
            room_id=room_id,
            pattern_length=len(pattern),
        )
        return False


def lookup_data_key(data: Mapping[str, Any], key: str, default: object = None) -> object:
    """Look up a direct or dot-traversed key strictly within structured event data."""
    if key in data:
        return data[key]
    if "." not in key:
        return default
    current: object = data
    for segment in key.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return default
        current = current[segment]
    return current
