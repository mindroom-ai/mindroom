"""One-time conversion of aggregate Matrix thread tag state during admitted room recovery."""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import nio
from aiohttp import ClientError

from mindroom.logging_config import get_logger
from mindroom.matrix.history_visibility import RoomHistoryState
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.matrix.room_power import (
    create_content_room_version,
    privileged_creators,
    state_power_level,
    user_power_level,
    valid_power_levels,
)
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.matrix_identifiers import has_agent_username
from mindroom.requester_identity import is_historical_managed_entity_id, is_persisted_managed_entity_id
from mindroom.thread_tags import (
    SNOOZED_THREAD_TAG,
    THREAD_TAG_ORIGINAL_TS,
    THREAD_TAGS_EVENT_TYPE,
    ThreadTagsError,
    is_thread_tag_tombstone,
    normalize_tag_name,
    parse_thread_tag_record,
    parse_thread_tag_state_key,
    thread_tag_mutation_lock,
    thread_tag_state_key,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Mapping

    from aiohttp import ClientResponse

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["prepare_thread_tag_upgrade"]

logger = get_logger(__name__)
_AUTHORITY_TYPES = ("m.room.create", "m.room.member", "m.room.history_visibility", "m.room.power_levels")
_TAG_FIELDS = {"set_by", "set_at", "note", "data"}
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
type _HistoryProof = tuple[Mapping[str, Any] | None, int]
type _StateObserver = Callable[[str, Mapping[str, object]], Awaitable[None]]


class _UnreadableStateError(RuntimeError):
    """A read failed to establish the required state."""


_READ_ERRORS = (_UnreadableStateError, ClientError, OSError, nio.LocalProtocolError)


# LEGACY_COMPAT: Aggregate room state keyed by a thread root, with flat metadata in a `tags` map.
# Legacy format: Chat formerly wrote the entire map, including integer millisecond dates.
# Last legacy release: schema-based recovery; Chat replaced the aggregate writer before its tagged releases.
# Handling: Preserve authenticated, history-visible metadata; never replace current per-tag keys or wake old snoozes.
# Coverage: tests/test_legacy_thread_tags.py.
def _plan(
    source: Mapping[str, Any],
    writer: str,
    config: Config,
    paths: RuntimePaths,
) -> dict[str, dict[str, Any]]:
    content, sender, ts = source.get("content"), source.get("sender"), source.get("origin_server_ts")
    if (
        type(ts) is not int
        or not 0 <= ts <= min(2**53 - 1, time.time_ns() // 1_000_000)
        or not isinstance(event_id := source.get("event_id"), str)
        or not event_id.startswith("$")
        or not isinstance(content, dict)
        or content.keys() != {"tags"}
        or not isinstance(tags := content["tags"], dict)
        or not isinstance(sender, str)
        or try_parse_historical_matrix_user_id(sender) is None
        or _server(sender) != _server(writer)
    ):
        return {}
    can_attribute = has_agent_username(sender) and is_persisted_managed_entity_id(sender, config, paths)
    plan: dict[str, dict[str, Any]] = {}
    for name, payload in tags.items():
        tag = normalize_tag_name(name)
        if tag in plan or not isinstance(payload, dict) or payload.keys() - _TAG_FIELDS:
            return {}
        date = payload.get("set_at")
        if type(date) is int:
            date = (_EPOCH + timedelta(milliseconds=date)).isoformat()
        if not isinstance(date, str) or not _ISO_DATE.fullmatch(date):
            return {}
        normalized = {**payload, "set_at": date}
        record = parse_thread_tag_record(tag, normalized)
        if (
            record is None
            or try_parse_historical_matrix_user_id(record.set_by) is None
            or (record.set_by != sender and not can_attribute)
        ):
            return {}
        plan[tag] = normalized | {"set_by": record.set_by, THREAD_TAG_ORIGINAL_TS: ts}
    return plan


def _server(user_id: str) -> str:
    return user_id.partition(":")[2]


def _legacy_source(event: Mapping[str, Any]) -> bool:
    return (
        event.get("type") == THREAD_TAGS_EVENT_TYPE
        and isinstance(key := event.get("state_key"), str)
        and key.startswith("$")
        and len(key) > 1
        and not any(c.isspace() for c in key)
        and bool(event.get("content"))
        and event["content"] != {"tags": {}}
    )


async def _read_key(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    key: str,
    *,
    full: bool = False,
) -> dict[str, Any] | None:
    if full:
        # As for schedules, bare content cannot authenticate a sender or identify a source revision.
        response = await client._send(
            nio.RoomGetStateEventResponse,
            "GET",
            nio.Api._build_path(["rooms", room_id, "state", event_type, key], {"format": "event"}),
            response_data=(event_type, key, room_id),
        )
    else:
        response = await client.room_get_state_event(room_id, event_type, key)
    if isinstance(response, nio.RoomGetStateEventResponse) and _ok(response) and isinstance(response.content, dict):
        body = response.content
        if full and (
            body.get("room_id", room_id) != room_id
            or body.get("type") != event_type
            or body.get("state_key") != key
            or not isinstance(body.get("content"), dict)
            or not isinstance(event_id := body.get("event_id"), str)
            or not event_id.startswith("$")
            or not isinstance(body.get("sender"), str)
            or type(body.get("origin_server_ts")) is not int
        ):
            raise _UnreadableStateError
        return body
    if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        return None
    raise _UnreadableStateError


def _ok(response: nio.Response) -> bool:
    transport = cast("ClientResponse | None", response.transport_response)
    return transport is None or transport.status == 200


def _same_event(current: dict[str, Any] | None, expected: Mapping[str, Any] | None, room_id: str) -> bool:
    if expected is None:
        return current is None
    return (
        current is not None
        and current.get("room_id", room_id) == room_id
        and all(
            current.get(field) == expected[field]
            for field in ("type", "state_key", "event_id", "sender", "origin_server_ts", "content")
        )
    )


def _local_audience(state: nio.RoomGetStateResponse, writer: str) -> bool:
    # Chat can trust this verified publisher with attribution and the clock for local viewers.
    return all(
        _server(event["state_key"]) == _server(writer)
        for event in state.events
        if event.get("type") == "m.room.member" and event["content"].get("membership") in ("join", "invite")
    )


async def _read_history_proof(client: nio.AsyncClient, room_id: str) -> _HistoryProof:
    # Read the full authorization slice once, even on servers without exact-type filtering.
    response = await read_filtered_room_state(client, room_id, _AUTHORITY_TYPES)
    if not isinstance(response, nio.RoomGetStateResponse) or response.room_id != room_id or not _ok(response):
        raise _UnreadableStateError
    history = RoomHistoryState.from_response(response)
    writer, create = client.user_id, history.create_event
    if (
        create is None
        or history.visibility != "shared"
        or writer not in history.joined_members
        or not _local_audience(response, writer)
    ):
        raise _UnreadableStateError
    explicit = history.visibility_event
    policy = explicit or create
    ts, sender = policy.get("origin_server_ts"), policy.get("sender")
    if type(ts) is not int or ts < 0 or not isinstance(sender, str) or _server(sender) != _server(writer):
        raise _UnreadableStateError
    power = next(
        (e["content"] for e in response.events if (e["type"], e["state_key"]) == ("m.room.power_levels", "")),
        None,
    )
    if not isinstance(power, dict) or not valid_power_levels(
        power,
        room_version=create_content_room_version(create["content"]),
    ):
        raise _UnreadableStateError
    required = state_power_level(power, THREAD_TAGS_EVENT_TYPE)
    if required is None or user_power_level(power, writer, privileged_creators(create)) < required:
        raise _UnreadableStateError
    # Prove the server honours format=event by matching the immutable create event from authoritative state.
    if not _same_event(await _read_key(client, room_id, "m.room.create", "", full=True), create, room_id):
        raise _UnreadableStateError
    # Default shared covers the whole initial history. An explicit policy covers strictly later events only.
    return explicit, ts + (explicit is not None)


async def _put(client: nio.AsyncClient, room_id: str, key: str, content: dict[str, Any]) -> bool:
    result = await client.room_put_state(
        room_id=room_id,
        event_type=THREAD_TAGS_EVENT_TYPE,
        state_key=key,
        content=content,
    )
    return isinstance(result, nio.RoomPutStateResponse)


def _canonical_coverage(tag: str, current: Mapping[str, Any]) -> bool:
    # Only retire fallback data when Chat as well as the backend can read the occupying record.
    date = current.get("set_at")
    return (
        isinstance(date, str) and bool(_ISO_DATE.fullmatch(date)) and parse_thread_tag_record(tag, current) is not None
    )


async def _verify_destination(
    client: nio.AsyncClient,
    room_id: str,
    tag: str,
    key: str,
    source_ts: int,
    observe_import: Callable[[Mapping[str, Any]], Awaitable[None]],
) -> str | None:
    event = await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, key, full=True)
    if event is None:
        return "destination_unverified"
    current = event["content"]
    canonical = _canonical_coverage(tag, current)
    if not canonical and not is_thread_tag_tombstone(current):
        return "destination_unverified"
    imported_at = current.get(THREAD_TAG_ORIGINAL_TS)
    if type(imported_at) is int:
        if canonical and 0 <= imported_at <= min(event["origin_server_ts"], 2**53 - 1):
            await observe_import(event)
        if imported_at != source_ts:
            return "source_changed_since_import"
    return None


async def _upgrade_thread(  # noqa: C901, PLR0911 - stop before each effect when its prerequisites fail
    client: nio.AsyncClient,
    room_id: str,
    source: Mapping[str, Any],
    addresses: Mapping[tuple[str, str], list[str]],
    plan: dict[str, dict[str, Any]],
    history: _HistoryProof,
    admitted: Callable[[], Awaitable[bool]],
    observe_import: Callable[[Mapping[str, Any]], Awaitable[None]],
) -> str | None:
    root = source["state_key"]
    policy, floor = history
    if source["origin_server_ts"] < floor:
        return "source_not_covered_by_shared_history"

    async def unchanged() -> bool:
        return _same_event(await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, root, full=True), source, room_id)

    async with thread_tag_mutation_lock(room_id, root):
        if not await admitted() or not await unchanged():
            return "source_changed_or_unadmitted"
        current_policy = await _read_key(client, room_id, "m.room.history_visibility", "", full=True)
        if not _same_event(current_policy, policy, room_id):
            return "history_changed"
        failure = None
        # Recover known imports before trying any new writes. A sibling's failure only bars source retirement.
        for tag in sorted(plan, key=lambda tag: (root, tag) not in addresses):
            keys = addresses.get((root, tag))
            if keys is not None and len(keys) != 1:
                failure = failure or "ambiguous_destination"
                continue
            key = thread_tag_state_key(root, tag) if keys is None else keys[0]
            # Even if a point read lags behind the snapshot, a known state key is not free.
            may_publish = keys is None and tag != SNOOZED_THREAD_TAG
            if may_publish and (not await unchanged() or not await admitted()):
                return "source_changed_or_unadmitted"
            try:
                if (
                    may_publish
                    and await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, key) is None
                    and not await _put(client, room_id, key, plan[tag])
                ):
                    reason = "publish_failed"
                else:
                    reason = await _verify_destination(
                        client,
                        room_id,
                        tag,
                        key,
                        source["origin_server_ts"],
                        observe_import,
                    )
            except _READ_ERRORS:
                reason = "invalid_or_unverified_state"
            failure = failure or reason
        if failure is not None:
            return failure
        if not await unchanged() or not await admitted():
            return "source_changed_or_unadmitted"
        return None if await _put(client, room_id, root, {}) else "retirement_failed"


async def _observe_import(
    room_id: str,
    config: Config,
    paths: RuntimePaths,
    observe: _StateObserver,
    event: Mapping[str, Any],
) -> None:
    if is_historical_managed_entity_id(event["sender"], config, paths):
        try:
            await observe(room_id, event)
        except Exception as exc:
            # Keep the source available for recovery if checkpointing fails.
            raise _UnreadableStateError from exc


async def _upgrade(
    client: nio.AsyncClient,
    snapshot: nio.RoomGetStateResponse,
    sources: list[dict[str, Any]],
    config: Callable[[], Config],
    paths: RuntimePaths,
    admitted: Callable[[], Awaitable[bool]],
    observe: _StateObserver,
) -> None:
    room_id = snapshot.room_id
    live_config = config()
    if not await admitted() or not is_persisted_managed_entity_id(client.user_id, live_config, paths):
        return
    try:
        history = await _read_history_proof(client, room_id)
    except (*_READ_ERRORS, ValueError):
        logger.warning("legacy_thread_tag_upgrade_skipped", room_id=room_id, reason="unverified_room")
        return
    observe_import = partial(_observe_import, room_id, live_config, paths, observe)
    addresses: dict[tuple[str, str], list[str]] = {}
    for event in snapshot.events:
        if event.get("type") == THREAD_TAGS_EVENT_TYPE and (key := parse_thread_tag_state_key(event["state_key"])):
            addresses.setdefault(key, []).append(event["state_key"])
    for source in sources:
        reason = "unverified_source"
        try:
            if not await admitted():
                return
            if plan := _plan(source, client.user_id, live_config, paths):
                reason = await _upgrade_thread(
                    client,
                    room_id,
                    source,
                    addresses,
                    plan,
                    history,
                    admitted,
                    observe_import,
                )
        except (*_READ_ERRORS, ThreadTagsError, OverflowError, ValueError, RecursionError):
            reason = "invalid_or_unverified_state"
        if reason is not None:
            logger.warning("legacy_thread_tag_upgrade_skipped", room_id=room_id, reason=reason)


async def _discover_and_upgrade(
    client: nio.AsyncClient,
    room_id: str,
    config: Callable[[], Config],
    paths: RuntimePaths,
    admitted: Callable[[], Awaitable[bool]],
    observe: _StateObserver,
) -> None:
    if not await admitted():
        return
    try:
        snapshot = await read_filtered_room_state(client, room_id, (THREAD_TAGS_EVENT_TYPE,))
    except _READ_ERRORS:
        logger.warning("legacy_thread_tag_upgrade_skipped", room_id=room_id, reason="unreadable_tag_state")
        return
    if not isinstance(snapshot, nio.RoomGetStateResponse) or snapshot.room_id != room_id or not _ok(snapshot):
        return
    if sources := [event for event in snapshot.events if _legacy_source(event)]:
        await _upgrade(client, snapshot, sources, config, paths, admitted, observe)


def prepare_thread_tag_upgrade(
    client: nio.AsyncClient,
    room_id: str,
    config: Callable[[], Config],
    paths: RuntimePaths,
    admitted: Callable[[], Awaitable[bool]],
    *,
    observe: _StateObserver,
    snapshot: nio.RoomGetStateResponse | None = None,
) -> Coroutine[object, object, None] | None:
    """Reuse an existing tag snapshot when available; otherwise discover legacy keys in the owned task."""
    if not has_agent_username(client.user_id):
        return None
    if snapshot is None:
        return _discover_and_upgrade(client, room_id, config, paths, admitted, observe)
    if snapshot.room_id != room_id or not _ok(snapshot):
        return None
    sources = [event for event in snapshot.events if _legacy_source(event)]
    return _upgrade(client, snapshot, sources, config, paths, admitted, observe) if sources else None
