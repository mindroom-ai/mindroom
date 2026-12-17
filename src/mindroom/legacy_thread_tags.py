"""One-time conversion of aggregate Matrix thread tag state during admitted room recovery."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import nio
from aiohttp import ClientError

from mindroom.logging_config import get_logger
from mindroom.matrix.client_session import single_attempt_transport
from mindroom.matrix.event_types import (
    ACTIVE_RUNS_EVENT_TYPE,
    AUTO_APPROVE_WINDOWS_EVENT_TYPE,
    BACKGROUND_JOBS_EVENT_TYPE,
    MINDROOM_ACCOUNTS_EVENT_TYPE,
    MINDROOM_SERVER_EVENT_TYPE,
    ROUTER_BINDING_EVENT_TYPE,
)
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
from mindroom.requester_identity import (
    is_historical_managed_entity_id,
    is_persisted_managed_entity_id,
    mindroom_user_id,
)
from mindroom.thread_snooze import SNOOZE_STALE_AFTER
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    THREAD_TAG_ORIGINAL_TS,
    THREAD_TAGS_EVENT_TYPE,
    ThreadTagsError,
    is_thread_tag_tombstone,
    is_valid_thread_tag_original_ts,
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
    from mindroom.thread_tags import ThreadTagRecord

__all__ = ["prepare_thread_tag_upgrade"]

logger = get_logger(__name__)
_SELF_KEYED_HINTS = (
    ACTIVE_RUNS_EVENT_TYPE,
    AUTO_APPROVE_WINDOWS_EVENT_TYPE,
    BACKGROUND_JOBS_EVENT_TYPE,
    MINDROOM_ACCOUNTS_EVENT_TYPE,
    MINDROOM_SERVER_EVENT_TYPE,
)
_AUTHORITY_TYPES = (
    "m.room.create",
    "m.room.member",
    "m.room.history_visibility",
    "m.room.power_levels",
    ROUTER_BINDING_EVENT_TYPE,
    *_SELF_KEYED_HINTS,
)
_TAG_FIELDS = {"set_by", "set_at", "note", "data"}
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
type _HistoryProof = tuple[Mapping[str, Any] | None, int]
type _ReadAuthority = Callable[[], Awaitable[tuple[Mapping[str, Any], Mapping[str, Any] | None, int]]]
type _StateObserver = Callable[[str, Mapping[str, object]], Awaitable[None]]


class _UnreadableStateError(RuntimeError):
    """A read failed to establish the required state."""


_READ_ERRORS = (_UnreadableStateError, ClientError, OSError, nio.LocalProtocolError)


# LEGACY_COMPAT: Aggregate room state keyed by a thread root, with flat metadata in a `tags` map.
# Legacy format: Chat formerly wrote the entire map, including integer millisecond dates.
# Last legacy release: schema-based recovery; Chat replaced the aggregate writer before its tagged releases.
# Handling: Preserve authenticated, history-visible metadata; never replace current per-tag keys or wake old snoozes.
# Coverage: tests/test_legacy_thread_tags.py, tests/test_thread_snooze_upgrade.py.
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
        normalized = {**payload, "set_at": date}
        # An old plain snoozed label is metadata, not a native snooze with a wake deadline.
        metadata_tag = RESOLVED_THREAD_TAG if tag == SNOOZED_THREAD_TAG and payload.get("data", {}) == {} else tag
        record = _parse_chat_readable_tag(metadata_tag, normalized)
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
) -> dict[str, Any] | None:
    # Bare content cannot prove provenance or distinguish state revisions.
    response = await client._send(
        nio.RoomGetStateEventResponse,
        "GET",
        nio.Api._build_path(["rooms", room_id, "state", event_type, key], {"format": "event"}),
        response_data=(event_type, key, room_id),
    )
    if isinstance(response, nio.RoomGetStateEventResponse) and _ok(response):
        body = response.content
        if (
            isinstance(body, dict)
            and body.get("room_id", room_id) == room_id
            and body.get("type") == event_type
            and body.get("state_key") == key
            and isinstance(body.get("content"), dict)
            and isinstance(event_id := body.get("event_id"), str)
            and event_id.startswith("$")
            and isinstance(body.get("sender"), str)
            and type(body.get("origin_server_ts")) is int
        ):
            return body
    if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        return None
    raise _UnreadableStateError


def _ok(response: nio.Response) -> bool:
    transport = cast("ClientResponse | None", response.transport_response)
    return transport is None or transport.status == 200


def _same_event(current: Mapping[str, Any] | None, expected: Mapping[str, Any] | None) -> bool:
    if expected is None:
        return current is None
    return current is not None and all(
        current[field] == expected[field]
        for field in ("type", "state_key", "event_id", "sender", "origin_server_ts", "content")
    )


def _local_audience(state: nio.RoomGetStateResponse, writer: str, config: Config, paths: RuntimePaths) -> bool:
    # These wire conventions only veto a write; none prove an account is managed.
    hints: list[object] = []
    for event in state.events:
        kind, key, content = event.get("type"), event.get("state_key"), event.get("content")
        if not isinstance(key, str) or not isinstance(content, dict):
            continue
        if kind == "m.room.member" and content.get("membership") in ("join", "invite"):
            if _server(key) != _server(writer):
                return False
            if has_agent_username(key):
                hints.append(key)
        elif kind == ROUTER_BINDING_EVENT_TYPE and not key:
            hints.append(content.get("user_id"))
        elif kind in _SELF_KEYED_HINTS and key == event.get("sender"):
            hints.append(key)
            if kind == MINDROOM_ACCOUNTS_EVENT_TYPE:
                hints.append(content.get("owner_user_id"))
                if isinstance(accounts := content.get("accounts"), list):
                    hints.extend(accounts)
    internal = mindroom_user_id(config, paths)
    return not any(
        isinstance(hint, str)
        and hint != internal
        and try_parse_historical_matrix_user_id(hint) is not None
        and not is_historical_managed_entity_id(hint, config, paths)
        for hint in hints
    )


async def _read_history_proof(
    client: nio.AsyncClient,
    room_id: str,
    config: Callable[[], Config],
    paths: RuntimePaths,
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None, int]:
    response = await read_filtered_room_state(client, room_id, _AUTHORITY_TYPES)
    if not isinstance(response, nio.RoomGetStateResponse) or response.room_id != room_id or not _ok(response):
        raise _UnreadableStateError
    history = RoomHistoryState.from_response(response)
    writer, create = client.user_id, history.create_event
    if (
        create is None
        or history.visibility != "shared"
        or writer not in history.joined_members
        or not _local_audience(response, writer, config(), paths)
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
    # Default shared covers the whole initial history. An explicit policy covers strictly later events only.
    return create, explicit, ts + (explicit is not None)


async def _prepare_room_upgrade(
    client: nio.AsyncClient,
    room_id: str,
    reconcile: Callable[[], Awaitable[bool]],
    read_authority: _ReadAuthority,
) -> _HistoryProof:
    create, policy, floor = await read_authority()
    # Verify event-envelope support against immutable state before trusting any tag point reads.
    if not _same_event(await _read_key(client, room_id, "m.room.create", ""), create):
        raise _UnreadableStateError
    if not await reconcile():
        raise _UnreadableStateError
    return policy, floor


async def _put(client: nio.AsyncClient, room_id: str, key: str, content: dict[str, Any]) -> bool:
    try:
        with single_attempt_transport():
            result = await client.room_put_state(
                room_id=room_id,
                event_type=THREAD_TAGS_EVENT_TYPE,
                state_key=key,
                content=content,
            )
    except (ClientError, OSError, nio.LocalProtocolError):
        return False
    return isinstance(result, nio.RoomPutStateResponse)


def _parse_chat_readable_tag(tag: str, content: Mapping[str, Any]) -> ThreadTagRecord | None:
    date = content.get("set_at")
    if type(date) is int:
        # Chat normalizes numeric milliseconds to ISO; the backend still parses the original content.
        try:
            date = (_EPOCH + timedelta(milliseconds=date)).isoformat()
        except OverflowError:
            return None
    if isinstance(date, str) and _ISO_DATE.fullmatch(date):
        return parse_thread_tag_record(tag, content)
    return None


def _old_snooze_tombstone(event: Mapping[str, Any], cutoff: int) -> bool:
    ts, content = event.get("origin_server_ts"), event.get("content")
    return type(ts) is int and 0 <= ts < cutoff and isinstance(content, dict) and is_thread_tag_tombstone(content)


async def _can_import_resolution(
    client: nio.AsyncClient,
    room_id: str,
    root: str,
    observed: list[dict[str, Any]],
) -> bool:
    # A cleared snooze can still owe a wake message; its retries check for resolution.
    cutoff = time.time_ns() // 1_000_000 - SNOOZE_STALE_AFTER // timedelta(milliseconds=1)
    key = thread_tag_state_key(root, SNOOZED_THREAD_TAG)
    if observed:
        if len(observed) != 1 or not _old_snooze_tombstone(observed[0], cutoff):
            return False
        observed_key = observed[0]["state_key"]
        current = await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, observed_key)
        if current is None or not _old_snooze_tombstone(current, cutoff):
            return False
        if observed_key == key:
            return True
    # A snapshot can miss a newer native write, including when it only showed a noncompact address.
    current = await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, key)
    return current is None or (not observed and _old_snooze_tombstone(current, cutoff))


async def _observe_coverage(
    event: dict[str, Any] | None,
    tag: str,
    planned: dict[str, Any],
    observe_import: Callable[[Mapping[str, Any]], Awaitable[None]],
) -> str | None:
    if event is None:
        return "destination_unverified"
    current = event["content"]
    canonical = _parse_chat_readable_tag(tag, current) is not None
    if not canonical and not is_thread_tag_tombstone(current):
        return "destination_unverified"
    imported_at = current.get(THREAD_TAG_ORIGINAL_TS)
    if canonical and is_valid_thread_tag_original_ts(imported_at, event["origin_server_ts"]):
        await observe_import(event)
    # Compare JSON payloads: Python dict equality would conflate booleans and numbers in tag data.
    if type(imported_at) is int and json.dumps(current, sort_keys=True) != json.dumps(planned, sort_keys=True):
        return "source_changed_since_import"
    return None


async def _upgrade_thread(  # noqa: C901 - stop before each effect when its prerequisites fail
    client: nio.AsyncClient,
    room_id: str,
    source: Mapping[str, Any],
    addresses: Mapping[tuple[str, str], list[dict[str, Any]]],
    plan: dict[str, dict[str, Any]],
    history: _HistoryProof,
    read_authority: _ReadAuthority,
    admitted: Callable[[], Awaitable[bool]],
    observe_import: Callable[[Mapping[str, Any]], Awaitable[None]],
) -> str | None:
    root = source["state_key"]
    policy, floor = history
    if source["origin_server_ts"] < floor:
        return "source_not_covered_by_shared_history"

    async def unchanged() -> bool:
        return _same_event(await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, root), source)

    async def write_blocker() -> str | None:
        if not await unchanged():
            return "source_changed_or_unadmitted"
        # A previous PUT can outlast a change to the history policy or the audience.
        try:
            _, current_policy, _ = await read_authority()
        except (*_READ_ERRORS, ValueError):
            return "unverified_room"
        if not _same_event(current_policy, policy):
            return "history_changed"
        return None if await admitted() else "source_changed_or_unadmitted"

    async with thread_tag_mutation_lock(room_id, root):
        if not await admitted() or not await unchanged():
            return "source_changed_or_unadmitted"
        failure = None
        # Recover known imports before trying any new writes. Observation is not proof of whole-source coverage.
        for tag in sorted(plan, key=lambda tag: (root, tag) not in addresses):
            known = addresses.get((root, tag))
            if known is not None and len(known) != 1:
                failure = failure or "ambiguous_destination"
                continue
            key = thread_tag_state_key(root, tag) if known is None else known[0]["state_key"]
            try:
                event = await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, key)
                # Even if a point read lags, a key known to the snapshot is not free.
                if event is None and known is None:
                    if tag == SNOOZED_THREAD_TAG:
                        failure = failure or "legacy_snooze_no_destination"
                        continue
                    if tag == RESOLVED_THREAD_TAG and not await _can_import_resolution(
                        client,
                        room_id,
                        root,
                        addresses.get((root, SNOOZED_THREAD_TAG), []),
                    ):
                        failure = failure or "snooze_wake_pending"
                        continue
                    if blocker := await write_blocker():
                        return blocker
                    if not await _put(client, room_id, key, plan[tag]):
                        failure = failure or "publish_failed"
                    # A lost response can hide an accepted import that will never echo in sync.
                    event = await _read_key(client, room_id, THREAD_TAGS_EVENT_TYPE, key)
                reason = await _observe_coverage(event, tag, plan[tag], observe_import)
            except _READ_ERRORS:
                reason = "invalid_or_unverified_state"
            failure = failure or reason
        if failure is not None:
            return failure
        if blocker := await write_blocker():
            return blocker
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
    reconcile: Callable[[], Awaitable[bool]],
) -> None:
    room_id = snapshot.room_id
    live_config = config()
    if not await admitted() or not is_persisted_managed_entity_id(client.user_id, live_config, paths):
        return
    read_authority = partial(_read_history_proof, client, room_id, config, paths)
    try:
        history = await _prepare_room_upgrade(client, room_id, reconcile, read_authority)
    except (*_READ_ERRORS, ValueError):
        logger.warning("legacy_thread_tag_upgrade_skipped", room_id=room_id, reason="unverified_room")
        return
    observe_import = partial(_observe_import, room_id, live_config, paths, observe)
    addresses: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in snapshot.events:
        if event.get("type") == THREAD_TAGS_EVENT_TYPE and (key := parse_thread_tag_state_key(event["state_key"])):
            addresses.setdefault(key, []).append(event)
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
                    read_authority,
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
    reconcile: Callable[[], Awaitable[bool]],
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
        await _upgrade(client, snapshot, sources, config, paths, admitted, observe, reconcile)


def prepare_thread_tag_upgrade(
    client: nio.AsyncClient,
    room_id: str,
    config: Callable[[], Config],
    paths: RuntimePaths,
    admitted: Callable[[], Awaitable[bool]],
    *,
    observe: _StateObserver,
    reconcile: Callable[[], Awaitable[bool]],
    snapshot: nio.RoomGetStateResponse | None = None,
) -> Coroutine[object, object, None] | None:
    """Reuse an existing tag snapshot when available; otherwise discover legacy keys in the owned task."""
    if not has_agent_username(client.user_id):
        return None
    if snapshot is None:
        return _discover_and_upgrade(client, room_id, config, paths, admitted, observe, reconcile)
    if snapshot.room_id != room_id or not _ok(snapshot):
        return None
    sources = [event for event in snapshot.events if _legacy_source(event)]
    return _upgrade(client, snapshot, sources, config, paths, admitted, observe, reconcile) if sources else None
