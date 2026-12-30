"""Daily room-scoped snapshots of thread-tag usage for cache-stable prompts.

Automatic enrichment can use a ranked list of the room's short tags, after
verifying its current history policy. The list is rebuilt at most once per
day at local midnight instead of on every tag change.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, cast
from weakref import WeakValueDictionary
from zoneinfo import ZoneInfo

import nio

from mindroom.constants import tracking_dir
from mindroom.durable_write import write_json_file_durable
from mindroom.logging_config import get_logger
from mindroom.matrix.history_visibility import RoomHistoryState, is_valid_history_timestamp, read_event_timestamp
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES, read_filtered_room_state
from mindroom.thread_tags import (
    AUTOMATIC_THREAD_TAG_EXCLUSIONS,
    COERCED_TAG_MAX_LENGTH,
    THREAD_TAGS_EVENT_TYPE,
    list_tagged_threads,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "claim_vocabulary_check",
    "format_tag_vocabulary_with_counts",
    "maybe_rebuild_tag_vocabulary",
]

logger = get_logger("mindroom.thread_tag_vocabulary")

_VOCABULARY_TAG_LIMIT = 20
_REBUILD_BOUNDARY_HOUR = 0
_VOCABULARY_DIRECTORY = "thread_tag_vocabulary"
# Earlier snapshots did not check history visibility and must not be offered after an upgrade.
_SNAPSHOT_VERSION = 2
_REBUILD_FAILURE_RETRY_DELAY = timedelta(minutes=5)
_MAX_TRACKED_ROOM_SCOPES = 2048
_VOCABULARY_STATE_TYPES = (*AUTHORIZATION_STATE_TYPES, THREAD_TAGS_EVENT_TYPE)

type _VocabularyScopeKey = tuple[Path, str]

# These in-memory maps keep the per-response pre-queue check free of file IO.
# Reservations prevent unrelated thread responses from creating a daily rebuild herd.
_last_confirmed_fresh_boundaries: OrderedDict[_VocabularyScopeKey, datetime] = OrderedDict()
_reserved_rebuild_boundaries: OrderedDict[_VocabularyScopeKey, datetime] = OrderedDict()
_rebuild_retry_not_before: OrderedDict[_VocabularyScopeKey, datetime] = OrderedDict()
_rebuild_locks: WeakValueDictionary[_VocabularyScopeKey, asyncio.Lock] = WeakValueDictionary()


@dataclass(frozen=True, slots=True)
class _TagUsage:
    """One tag with its usage count across threads."""

    tag: str
    count: int


@dataclass(frozen=True, slots=True)
class _TagVocabularySnapshot:
    """Ranked tag usage under the policy verified at build time."""

    built_at: datetime
    tags: tuple[_TagUsage, ...]
    policy_event_id: str | None = None


def _scope_key(runtime_paths: RuntimePaths, room_id: str) -> _VocabularyScopeKey:
    return runtime_paths.storage_root, room_id


def _remember_boundary(
    boundaries: OrderedDict[_VocabularyScopeKey, datetime],
    scope_key: _VocabularyScopeKey,
    boundary: datetime,
) -> None:
    """Remember one room boundary while bounding process-lifetime state."""
    boundaries[scope_key] = boundary
    boundaries.move_to_end(scope_key)
    while len(boundaries) > _MAX_TRACKED_ROOM_SCOPES:
        boundaries.popitem(last=False)


def _rebuild_lock(scope_key: _VocabularyScopeKey) -> asyncio.Lock:
    """Return the shared live rebuild lock for one room scope."""
    lock = _rebuild_locks.get(scope_key)
    if lock is None:
        lock = asyncio.Lock()
        _rebuild_locks[scope_key] = lock
    return lock


def _snapshot_path(runtime_paths: RuntimePaths, room_id: str) -> Path:
    room_digest = hashlib.sha256(room_id.encode()).hexdigest()
    return tracking_dir(runtime_paths) / _VOCABULARY_DIRECTORY / f"{room_digest}.json"


def _parse_built_at(value: object) -> datetime | None:
    """Parse one aware build timestamp."""
    if not isinstance(value, str):
        return None
    try:
        built_at = datetime.fromisoformat(value)
    except ValueError:
        return None
    if built_at.tzinfo is None:
        return None
    return built_at


def _parse_tag_usage_entry(entry: object) -> _TagUsage | None:
    """Parse one persisted tag-usage entry."""
    if not isinstance(entry, Mapping):
        return None
    typed_entry = cast("Mapping[str, object]", entry)
    tag = typed_entry.get("tag")
    count = typed_entry.get("count")
    if not isinstance(tag, str) or not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return None
    return _TagUsage(tag=tag, count=count)


def _parse_snapshot_payload(payload: object, *, room_id: str) -> _TagVocabularySnapshot | None:
    """Parse one persisted snapshot payload, treating malformed data as absent."""
    if not isinstance(payload, Mapping):
        return None
    typed_payload = cast("Mapping[str, object]", payload)
    if typed_payload.get("version") != _SNAPSHOT_VERSION or typed_payload.get("room_id") != room_id:
        return None

    built_at = _parse_built_at(typed_payload.get("built_at"))
    policy_event_id = typed_payload.get("policy_event_id")
    if (
        built_at is None
        or "policy_event_id" not in typed_payload
        or (policy_event_id is not None and not isinstance(policy_event_id, str))
    ):
        return None

    raw_tags = typed_payload.get("tags")
    if not isinstance(raw_tags, list):
        return None
    usages: list[_TagUsage] = []
    for entry in raw_tags:
        usage = _parse_tag_usage_entry(entry)
        if usage is None:
            return None
        if usage.tag not in AUTOMATIC_THREAD_TAG_EXCLUSIONS:
            usages.append(usage)

    return _TagVocabularySnapshot(built_at=built_at, tags=tuple(usages), policy_event_id=policy_event_id)


def _load_tag_vocabulary_snapshot(
    runtime_paths: RuntimePaths,
    room_id: str,
) -> _TagVocabularySnapshot | None:
    """Load one room's vocabulary snapshot, or None when absent or malformed."""
    path = _snapshot_path(runtime_paths, room_id)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    return _parse_snapshot_payload(payload, room_id=room_id)


def _most_recent_rebuild_boundary(now: datetime, timezone_name: str) -> datetime:
    """Return the most recent local-midnight rebuild boundary."""
    local_now = now.astimezone(ZoneInfo(timezone_name))
    return local_now.replace(hour=_REBUILD_BOUNDARY_HOUR, minute=0, second=0, microsecond=0)


def _snapshot_is_stale(
    snapshot: _TagVocabularySnapshot | None,
    *,
    now: datetime,
    timezone_name: str,
) -> bool:
    """Return whether the snapshot predates the most recent daily boundary."""
    if snapshot is None:
        return True
    return snapshot.built_at < _most_recent_rebuild_boundary(now, timezone_name)


def claim_vocabulary_check(
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    now: datetime,
) -> bool:
    """Claim one room's due background freshness check without file IO."""
    scope_key = _scope_key(runtime_paths, room_id)
    boundary = _most_recent_rebuild_boundary(now, config.timezone)
    confirmed_boundary = _last_confirmed_fresh_boundaries.get(scope_key)
    if confirmed_boundary is not None and confirmed_boundary >= boundary:
        return False

    retry_not_before = _rebuild_retry_not_before.get(scope_key)
    if retry_not_before is not None:
        if retry_not_before > now:
            return False
        _rebuild_retry_not_before.pop(scope_key, None)

    reserved_boundary = _reserved_rebuild_boundaries.get(scope_key)
    if reserved_boundary is not None and reserved_boundary >= boundary:
        return False
    _remember_boundary(_reserved_rebuild_boundaries, scope_key, boundary)
    return True


def _release_rebuild_claim(scope_key: _VocabularyScopeKey, boundary: datetime) -> None:
    reserved_boundary = _reserved_rebuild_boundaries.get(scope_key)
    if reserved_boundary is not None and reserved_boundary <= boundary:
        _reserved_rebuild_boundaries.pop(scope_key, None)


def _public_room_policy(response: nio.RoomGetStateResponse) -> tuple[str | None, int | None] | None:
    """Read the policy identity and cutoff, or deny room-wide vocabulary for this snapshot."""
    try:
        state = RoomHistoryState.from_response(response)
    except ValueError:
        return None
    if state.visibility not in {"shared", "world_readable"}:
        return None
    event = state.visibility_event
    if event is None:
        return (None, None) if state.has_initial_visibility else None
    event_id, timestamp = event.get("event_id"), event.get("origin_server_ts")
    if not isinstance(event_id, str) or not is_valid_history_timestamp(timestamp):
        return None
    return event_id, timestamp


async def _read_public_room_state(
    client: nio.AsyncClient,
    room_id: str,
    runtime_paths: RuntimePaths,
    event_types: tuple[str, ...],
    *,
    now: datetime,
    boundary: datetime,
) -> tuple[nio.RoomGetStateResponse, str | None, int | None] | None:
    """Read and authorize one snapshot, recording the appropriate cache outcome on failure."""
    scope_key = _scope_key(runtime_paths, room_id)
    try:
        response = await read_filtered_room_state(client, room_id, event_types)
    except Exception:
        response = None
    if not isinstance(response, nio.RoomGetStateResponse):
        # Do not offer a cached snapshot without live verification, but keep it for recovery.
        _remember_boundary(_rebuild_retry_not_before, scope_key, now + _REBUILD_FAILURE_RETRY_DELAY)
        return None
    policy = _public_room_policy(response)
    if policy is None:
        _snapshot_path(runtime_paths, room_id).unlink(missing_ok=True)
        _remember_boundary(_last_confirmed_fresh_boundaries, scope_key, boundary)
        _rebuild_retry_not_before.pop(scope_key, None)
        return None
    policy_event_id, visibility_ts = policy
    return response, policy_event_id, visibility_ts


async def _count_tag_usage(
    client: nio.AsyncClient,
    room_id: str,
    state_events: Sequence[Mapping[str, object]],
    *,
    visibility_ts: int | None,
) -> Counter[str]:
    """Count only tags visible to the whole room, not to a particular membership."""

    async def allows_timestamp(timestamp: object) -> bool:
        return is_valid_history_timestamp(timestamp) and (visibility_ts is None or timestamp >= visibility_ts)

    async def allows_root(root: str) -> bool:
        return await allows_timestamp(await read_event_timestamp(client, room_id, root))

    listing = await list_tagged_threads(
        client,
        room_id,
        state_events=state_events,
        allows_timestamp=allows_timestamp if visibility_ts is not None else None,
        allows_thread_root=allows_root if visibility_ts is not None else None,
    )
    usage: Counter[str] = Counter()
    for state in listing.tag_state.values():
        usage.update(state.tags.keys())
    return usage


def _ranked_tag_usage(usage: Counter[str]) -> tuple[_TagUsage, ...]:
    """Rank model-reproducible tags by usage, tie-broken alphabetically."""
    ranked = sorted(
        (
            (tag, count)
            for tag, count in usage.items()
            if len(tag) <= COERCED_TAG_MAX_LENGTH and tag not in AUTOMATIC_THREAD_TAG_EXCLUSIONS
        ),
        key=lambda item: (-item[1], item[0]),
    )
    return tuple(_TagUsage(tag=tag, count=count) for tag, count in ranked[:_VOCABULARY_TAG_LIMIT])


def _write_snapshot(
    runtime_paths: RuntimePaths,
    room_id: str,
    snapshot: _TagVocabularySnapshot,
) -> None:
    """Persist one room snapshot durably."""
    payload = {
        "version": _SNAPSHOT_VERSION,
        "room_id": room_id,
        "built_at": snapshot.built_at.isoformat(),
        "policy_event_id": snapshot.policy_event_id,
        "tags": [{"tag": usage.tag, "count": usage.count} for usage in snapshot.tags],
    }
    write_json_file_durable(
        _snapshot_path(runtime_paths, room_id),
        payload,
        indent=2,
        trailing_newline=True,
    )


async def maybe_rebuild_tag_vocabulary(
    client: nio.AsyncClient,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    now: datetime,
    return_verified: bool = False,
) -> _TagVocabularySnapshot | None:
    """Check daily freshness, or revalidate live room policy before offering tags to enrichment."""
    scope_key = _scope_key(runtime_paths, room_id)
    boundary = _most_recent_rebuild_boundary(now, config.timezone)
    try:
        async with _rebuild_lock(scope_key):
            confirmed_boundary = _last_confirmed_fresh_boundaries.get(scope_key)
            confirmed_today = confirmed_boundary is not None and confirmed_boundary >= boundary
            retry_not_before = _rebuild_retry_not_before.get(scope_key)
            cooling_down = retry_not_before is not None and retry_not_before > now
            if not return_verified and (confirmed_today or cooling_down):
                return None

            snapshot = _load_tag_vocabulary_snapshot(runtime_paths, room_id)
            if _snapshot_is_stale(snapshot, now=now, timezone_name=config.timezone):
                snapshot = None
            event_types = AUTHORIZATION_STATE_TYPES if snapshot is not None else _VOCABULARY_STATE_TYPES
            public_state = await _read_public_room_state(
                client,
                room_id,
                runtime_paths,
                event_types,
                now=now,
                boundary=boundary,
            )
            if public_state is None:
                return None
            response, policy_event_id, visibility_ts = public_state
            if (
                snapshot is not None
                and snapshot.policy_event_id == policy_event_id
                and (visibility_ts is None or snapshot.built_at.timestamp() * 1000 >= visibility_ts)
            ):
                _remember_boundary(_last_confirmed_fresh_boundaries, scope_key, boundary)
                _rebuild_retry_not_before.pop(scope_key, None)
                return snapshot

            # Never offer a stale snapshot or one built under a different policy event.
            _snapshot_path(runtime_paths, room_id).unlink(missing_ok=True)
            if cooling_down:
                return None

            # A full-state fallback already includes both tags and their governing policy.
            if (
                event_types == AUTHORIZATION_STATE_TYPES
                and getattr(response, "is_strict_filtered_state", False) is True
            ):
                public_state = await _read_public_room_state(
                    client,
                    room_id,
                    runtime_paths,
                    _VOCABULARY_STATE_TYPES,
                    now=now,
                    boundary=boundary,
                )
                if public_state is None:
                    return None
                response, policy_event_id, visibility_ts = public_state

            usage = await _count_tag_usage(
                client,
                room_id,
                response.events,
                visibility_ts=visibility_ts,
            )
            rebuilt = _TagVocabularySnapshot(
                built_at=now,
                tags=_ranked_tag_usage(usage),
                policy_event_id=policy_event_id,
            )
            _write_snapshot(runtime_paths, room_id, rebuilt)
            _remember_boundary(_last_confirmed_fresh_boundaries, scope_key, boundary)
            _rebuild_retry_not_before.pop(scope_key, None)
            logger.info(
                "Rebuilt thread tag vocabulary snapshot",
                room_id=room_id,
                tag_count=len(rebuilt.tags),
                top_tags=[usage.tag for usage in rebuilt.tags],
            )
            return rebuilt
    except Exception:
        _remember_boundary(
            _rebuild_retry_not_before,
            scope_key,
            now + _REBUILD_FAILURE_RETRY_DELAY,
        )
        raise
    finally:
        _release_rebuild_claim(scope_key, boundary)


def format_tag_vocabulary_with_counts(snapshot: _TagVocabularySnapshot | None) -> str:
    """Format the ranked tag list with usage counts for initial enrichment."""
    if snapshot is None or not snapshot.tags:
        return "(no reusable short tags in use yet)"
    return "\n".join(f"- {usage.tag} ({usage.count})" for usage in snapshot.tags[:_VOCABULARY_TAG_LIMIT])
