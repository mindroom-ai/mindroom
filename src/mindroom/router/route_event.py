"""Shared wire contract for hidden routes and the context they carry to their responder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    AUTOMATION_ORIGIN_KEY,
    MID_TURN_MODE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.matrix.provenance import stamped
from mindroom.matrix_content_keys import (
    ROUTE_DISPOSITION_KEY,
    ROUTE_EVENT_TYPE,
    ROUTE_HAS_MEDIA_KEY,
    ROUTE_PROMPT_STRUCTURED_KEY,
    ROUTE_REVISION_KEY,
    ROUTE_TEAM_OWNER_KEY,
    ROUTE_TOO_LARGE_KEY,
    ROUTE_TOO_LARGE_NOTICE,
    ROUTE_VOICE_TRANSCRIPTS_KEY,
    ROUTE_VOICE_TRANSCRIPTS_LIMIT,
    SCHEDULED_HISTORY_LIMIT_KEY,
    SCHEDULED_MODEL_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    SUPPRESS_PUSH_KEY,
)
from mindroom.turn_record import SourceDisposition
from mindroom.turn_restrictions import turn_restrictions_from_trusted_content

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.matrix.provenance import OutboundProvenance

__all__ = [
    "ROUTE_CONTENT_FORBIDDEN_KEYS",
    "ROUTE_SOURCE_MARKS",
    "ParsedRoute",
    "build_route_content",
    "parse_route_payload",
    "route_context_extra_content",
]

# Relay context fields that survive normalization without additional validation.
_ROUTE_CONTEXT_KEYS = (
    SOURCE_KIND_KEY,
    AUTOMATION_ORIGIN_KEY,
    ORIGINAL_SENDER_KEY,
    ATTACHMENT_IDS_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    SCHEDULED_HISTORY_LIMIT_KEY,
    SCHEDULED_MODEL_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    SUPPRESS_PUSH_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
    ROUTE_VOICE_TRANSCRIPTS_KEY,
    ROUTE_PROMPT_STRUCTURED_KEY,
    ROUTE_REVISION_KEY,
    ROUTE_TOO_LARGE_KEY,
    MID_TURN_MODE_KEY,
    TURN_RESTRICTIONS_KEY,
)
ROUTE_SOURCE_MARKS = (ROUTE_EVENT_TYPE, ROUTE_TEAM_OWNER_KEY, ROUTE_HAS_MEDIA_KEY)
ROUTE_CONTENT_FORBIDDEN_KEYS = (ROUTE_EVENT_TYPE, ROUTE_TEAM_OWNER_KEY, ROUTE_DISPOSITION_KEY)


def route_context_extra_content(content: Mapping[str, Any]) -> dict[str, Any]:
    """Retain context from a trusted steward's route, without forwarding a hook invocation."""
    extra = {key: content[key] for key in _ROUTE_CONTEXT_KEYS if key in content}
    if (disposition := SourceDisposition.from_value(content.get(ROUTE_DISPOSITION_KEY))) is not None:
        extra[ROUTE_DISPOSITION_KEY] = disposition.value
    # LEGACY_COMPAT: Through v2026.12.80 trusted watch routes carried HOOK_SOURCE_KEY without structured policy.
    # Decode conservative denials before dropping the hook field (test_legacy_hidden_watch_route_converts_to_denials_without_a_scope).
    if TURN_RESTRICTIONS_KEY not in extra and (legacy := turn_restrictions_from_trusted_content(content).to_dict()):
        extra[TURN_RESTRICTIONS_KEY] = legacy
    return extra


@dataclass(frozen=True)
class ParsedRoute:
    """The validated fields used to normalize a route as a text message."""

    owner_id: str
    event_ids: list[str]
    entities: list[str]
    thread_id: str | None
    source_marks: dict[str, Any]
    body: str
    content: Mapping[str, Any]


def build_route_content(
    *,
    entity: str,
    event_ids: list[str],
    thread_id: str | None,
    has_media: bool,
    team_members: list[str] | None,
    body: str,
    prompt_is_structured: bool,
    extra_content: Mapping[str, Any],
    source_content: Mapping[str, Any],
    voice_transcripts: dict[str, str],
    max_bytes: int,
    provenance: OutboundProvenance,
) -> dict[str, Any]:
    """Build the wire content, retaining any supplied revision and bounding the prompt and transcript sizes."""
    route = {"entity": entity, "event_ids": event_ids, "has_media": has_media}
    if thread_id is not None:
        route["thread_id"] = thread_id
    if team_members is not None:
        route["entities"] = team_members
    content: dict[str, Any] = {**extra_content, ROUTE_EVENT_TYPE: route}
    if voice_transcripts and len(json.dumps(voice_transcripts)) <= ROUTE_VOICE_TRANSCRIPTS_LIMIT:
        content[ROUTE_VOICE_TRANSCRIPTS_KEY] = voice_transcripts
    content |= {"body": body, ROUTE_PROMPT_STRUCTURED_KEY: prompt_is_structured}
    if ROUTE_REVISION_KEY in source_content:
        content[ROUTE_REVISION_KEY] = source_content[ROUTE_REVISION_KEY]
    sized = stamped(content, provenance, event_type=ROUTE_EVENT_TYPE)
    if len(json.dumps(sized, ensure_ascii=False, separators=(",", ":")).encode()) > max_bytes:
        content |= {"body": ROUTE_TOO_LARGE_NOTICE, ROUTE_TOO_LARGE_KEY: True}
    return content


def parse_route_payload(content: object) -> ParsedRoute:
    """Validate the route envelope, keeping optional legacy media and body fields permissive."""
    route = content.get(ROUTE_EVENT_TYPE) if isinstance(content, dict) else None
    if not isinstance(content, dict) or not isinstance(route, dict):
        msg = "Route has the wrong event type or names nothing"
        raise ValueError(msg)  # noqa: TRY004 - keep the wire envelope error distinct from invalid fields
    entity, event_ids, thread_id = route.get("entity"), route.get("event_ids"), route.get("thread_id")
    if (
        not isinstance(entity, str)
        or not entity
        or not isinstance(event_ids, list)
        or not event_ids
        or not all(isinstance(event_id, str) for event_id in event_ids)
        or not isinstance(thread_id, str | None)
    ):
        msg = "Route does not name its responder, the person's events and its thread"
        raise TypeError(msg)
    entities = route.get("entities", [entity])
    is_team = "entities" in route
    if is_team and (
        not isinstance(entities, list)
        or len(entities) < 2
        or not all(isinstance(member, str) and try_parse_historical_matrix_user_id(member) for member in entities)
        or len(set(entities)) != len(entities)
        or entity not in entities
    ):
        msg = "Route team members must be distinct Matrix user IDs and include its responder"
        raise TypeError(msg)
    voice_transcripts = content.get(ROUTE_VOICE_TRANSCRIPTS_KEY, {})
    if not isinstance(voice_transcripts, dict) or not all(
        isinstance(event_id, str) and isinstance(transcript, str) for event_id, transcript in voice_transcripts.items()
    ):
        msg = "Route voice transcripts must map event IDs to strings"
        raise TypeError(msg)
    body, has_media = content.get("body"), route.get("has_media")
    source_marks: dict[str, Any] = {ROUTE_EVENT_TYPE: event_ids}
    if isinstance(has_media, bool):
        source_marks[ROUTE_HAS_MEDIA_KEY] = has_media
    if is_team:
        source_marks[ROUTE_TEAM_OWNER_KEY] = entity
    return ParsedRoute(
        owner_id=entity,
        event_ids=event_ids,
        entities=entities,
        thread_id=thread_id,
        source_marks=source_marks,
        body=body if isinstance(body, str) else "",
        content=content,
    )
