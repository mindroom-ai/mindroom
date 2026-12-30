"""Tests for room-scoped daily thread-tag vocabulary snapshots."""

from __future__ import annotations

import json
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from weakref import WeakValueDictionary

import nio
import pytest

from mindroom.config.main import Config
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES
from mindroom.thread_summary import tag_vocabulary as thread_tag_vocabulary
from mindroom.thread_summary.tag_vocabulary import (
    _MAX_TRACKED_ROOM_SCOPES,
    _REBUILD_BOUNDARY_HOUR,
    _REBUILD_FAILURE_RETRY_DELAY,
    _VOCABULARY_TAG_LIMIT,
    _load_tag_vocabulary_snapshot,
    _most_recent_rebuild_boundary,
    _remember_boundary,
    _snapshot_is_stale,
    _TagUsage,
    _TagVocabularySnapshot,
    claim_vocabulary_check,
    format_tag_vocabulary_with_counts,
    maybe_rebuild_tag_vocabulary,
)
from mindroom.thread_tags import (
    THREAD_TAGS_EVENT_TYPE,
    SetThreadTagsIfEmptyResult,
    set_thread_tags_if_empty,
)
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_ROOM_A = "!a:localhost"
_ROOM_B = "!b:localhost"


@pytest.fixture(autouse=True)
def _reset_vocabulary_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate module-level freshness, reservation, retry, and lock state."""
    monkeypatch.setattr(thread_tag_vocabulary, "_last_confirmed_fresh_boundaries", OrderedDict())
    monkeypatch.setattr(thread_tag_vocabulary, "_reserved_rebuild_boundaries", OrderedDict())
    monkeypatch.setattr(thread_tag_vocabulary, "_rebuild_retry_not_before", OrderedDict())
    monkeypatch.setattr(thread_tag_vocabulary, "_rebuild_locks", WeakValueDictionary())


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return test_runtime_paths(tmp_path)


def _snapshot_file(runtime_paths: RuntimePaths, room_id: str) -> Path:
    return thread_tag_vocabulary._snapshot_path(runtime_paths, room_id)


def _write_snapshot_file(
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    built_at: datetime,
    tags: list[dict[str, object]],
    version: int = thread_tag_vocabulary._SNAPSHOT_VERSION,
    persisted_room_id: str | None = None,
) -> None:
    path = _snapshot_file(runtime_paths, room_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "version": version,
                "room_id": persisted_room_id or room_id,
                "built_at": built_at.isoformat(),
                "policy_event_id": None,
                "tags": tags,
            },
        ),
        encoding="utf-8",
    )


def _tag_state_event(thread_root_id: str, tag: str) -> dict[str, object]:
    return {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": json.dumps([thread_root_id, tag], separators=(",", ":")),
        "content": {
            "set_by": "@user:localhost",
            "set_at": "2026-07-01T00:00:00+00:00",
            "data": {},
        },
    }


def _client_with_room_state(room_states: dict[str, list[dict[str, object]]]) -> AsyncMock:
    client = AsyncMock()

    async def room_get_state(room_id: str) -> nio.RoomGetStateResponse:
        events = room_states[room_id]
        if not any(event["type"] == "m.room.history_visibility" for event in events):
            events = [{"type": "m.room.create", "state_key": "", "content": {}}, *events]
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    client.room_get_state = AsyncMock(side_effect=room_get_state)
    return client


def _config(timezone: str = "UTC") -> Config:
    return Config(timezone=timezone)


class TestMostRecentRebuildBoundary:
    """The daily rebuild boundary is local midnight."""

    def test_midday_returns_today_at_midnight(self) -> None:
        """During the day, the boundary is today's midnight."""
        now = datetime(2026, 7, 12, 15, 30, tzinfo=UTC)

        boundary = _most_recent_rebuild_boundary(now, "UTC")

        assert boundary == datetime(2026, 7, 12, _REBUILD_BOUNDARY_HOUR, 0, tzinfo=UTC)

    def test_exact_midnight_returns_itself(self) -> None:
        """At midnight, the new day's boundary is already active."""
        now = datetime(2026, 7, 12, 0, 0, tzinfo=UTC)

        boundary = _most_recent_rebuild_boundary(now, "UTC")

        assert boundary == now

    def test_boundary_uses_local_timezone(self) -> None:
        """The boundary is computed in the configured local timezone."""
        now = datetime(2026, 7, 12, 6, 0, tzinfo=UTC)

        boundary = _most_recent_rebuild_boundary(now, "America/Los_Angeles")

        assert boundary.hour == _REBUILD_BOUNDARY_HOUR
        assert (boundary.month, boundary.day) == (7, 11)


class TestSnapshotIsStale:
    """A snapshot is stale once a new daily boundary passes."""

    def test_missing_snapshot_is_stale(self) -> None:
        """A missing snapshot always counts as stale."""
        assert _snapshot_is_stale(
            None,
            now=datetime(2026, 7, 12, 12, 0, tzinfo=UTC),
            timezone_name="UTC",
        )

    def test_snapshot_before_boundary_is_stale(self) -> None:
        """A snapshot built before the current boundary is stale."""
        snapshot = _TagVocabularySnapshot(
            built_at=datetime(2026, 7, 11, 23, 59, tzinfo=UTC),
            tags=(),
        )

        assert _snapshot_is_stale(
            snapshot,
            now=datetime(2026, 7, 12, 12, 0, tzinfo=UTC),
            timezone_name="UTC",
        )

    def test_snapshot_after_boundary_is_fresh(self) -> None:
        """A snapshot built after the current boundary is fresh."""
        snapshot = _TagVocabularySnapshot(
            built_at=datetime(2026, 7, 12, 0, 1, tzinfo=UTC),
            tags=(),
        )

        assert not _snapshot_is_stale(
            snapshot,
            now=datetime(2026, 7, 12, 12, 0, tzinfo=UTC),
            timezone_name="UTC",
        )


def test_claim_vocabulary_check_reserves_each_room_once(tmp_path: Path) -> None:
    """The pre-queue claim suppresses duplicate checks without crossing rooms."""
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)

    assert claim_vocabulary_check(_ROOM_A, _config(), runtime_paths, now=now)
    assert not claim_vocabulary_check(_ROOM_A, _config(), runtime_paths, now=now)
    assert claim_vocabulary_check(_ROOM_B, _config(), runtime_paths, now=now)


def test_claim_vocabulary_check_opens_at_next_boundary(tmp_path: Path) -> None:
    """A confirmed room becomes due again only after the next boundary."""
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    scope_key = thread_tag_vocabulary._scope_key(runtime_paths, _ROOM_A)
    thread_tag_vocabulary._last_confirmed_fresh_boundaries[scope_key] = _most_recent_rebuild_boundary(now, "UTC")

    assert not claim_vocabulary_check(_ROOM_A, _config(), runtime_paths, now=now)
    assert claim_vocabulary_check(
        _ROOM_A,
        _config(),
        runtime_paths,
        now=datetime(2026, 7, 13, 12, 0, tzinfo=UTC),
    )


def test_room_scope_boundary_maps_are_lru_bounded(tmp_path: Path) -> None:
    """Room-scoped freshness state evicts its oldest entry at the shared bound."""
    runtime_paths = _runtime_paths(tmp_path)
    boundaries: OrderedDict[tuple[Path, str], datetime] = OrderedDict()
    boundary = datetime(2026, 7, 12, 0, 0, tzinfo=UTC)

    for index in range(_MAX_TRACKED_ROOM_SCOPES + 1):
        _remember_boundary(boundaries, (runtime_paths.storage_root, f"!room{index}:localhost"), boundary)

    assert len(boundaries) == _MAX_TRACKED_ROOM_SCOPES
    assert (runtime_paths.storage_root, "!room0:localhost") not in boundaries
    assert (runtime_paths.storage_root, f"!room{_MAX_TRACKED_ROOM_SCOPES}:localhost") in boundaries


def test_load_snapshot_missing_file_returns_none(tmp_path: Path) -> None:
    """A missing room snapshot loads as None."""
    assert _load_tag_vocabulary_snapshot(_runtime_paths(tmp_path), _ROOM_A) is None


def test_load_snapshot_omits_automatic_tag_exclusions_from_model_vocabulary(tmp_path: Path) -> None:
    """Existing snapshots must not advertise lifecycle state as topic tags."""
    runtime_paths = _runtime_paths(tmp_path)
    _write_snapshot_file(
        runtime_paths,
        _ROOM_A,
        built_at=datetime(2026, 7, 12, 5, 0, tzinfo=UTC),
        tags=[{"tag": "resolved", "count": 5}, {"tag": "bug", "count": 3}],
    )

    snapshot = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)

    assert snapshot is not None
    assert snapshot.tags == (_TagUsage(tag="bug", count=3),)
    assert "resolved" not in format_tag_vocabulary_with_counts(snapshot)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps(["wrong shape"]),
        json.dumps(
            {
                "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                "room_id": _ROOM_A,
                "built_at": "not-a-date",
                "policy_event_id": None,
                "tags": [],
            },
        ),
        json.dumps(
            {
                "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                "room_id": _ROOM_A,
                "built_at": "2026-07-12T05:00:00",
                "policy_event_id": None,
                "tags": [],
            },
        ),
        json.dumps(
            {
                "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                "room_id": _ROOM_A,
                "built_at": "2026-07-12T05:00:00+00:00",
                "policy_event_id": None,
                "tags": [{"tag": "bug"}],
            },
        ),
        json.dumps(
            {
                "version": 1,
                "policy_event_id": None,
                "room_id": _ROOM_A,
                "built_at": "2026-07-12T05:00:00+00:00",
                "tags": [],
            },
        ),
        json.dumps(
            {
                "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                "room_id": _ROOM_B,
                "policy_event_id": None,
                "built_at": "2026-07-12T05:00:00+00:00",
                "tags": [],
            },
        ),
        json.dumps(
            {
                "version": thread_tag_vocabulary._SNAPSHOT_VERSION,
                "room_id": _ROOM_A,
                "built_at": "2026-07-12T05:00:00+00:00",
                "tags": [],
            },
        ),
    ],
)
def test_load_snapshot_malformed_payload_returns_none(
    tmp_path: Path,
    payload: str,
) -> None:
    """Malformed room snapshots load as None instead of raising."""
    runtime_paths = _runtime_paths(tmp_path)
    path = _snapshot_file(runtime_paths, _ROOM_A)
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")

    assert _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A) is None


def test_load_snapshot_invalid_utf8_returns_none(tmp_path: Path) -> None:
    """Invalid UTF-8 is treated as a malformed absent snapshot."""
    runtime_paths = _runtime_paths(tmp_path)
    path = _snapshot_file(runtime_paths, _ROOM_A)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe")

    assert _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A) is None


@pytest.mark.asyncio
async def test_maybe_rebuild_counts_ranks_and_persists_one_room(tmp_path: Path) -> None:
    """A stale room snapshot is rebuilt from only that room's tag state."""
    client = _client_with_room_state(
        {
            _ROOM_A: [
                _tag_state_event("$t1", "resolved"),
                _tag_state_event("$t1", "bug"),
                _tag_state_event("$t1", "docs"),
                _tag_state_event("$t2", "bug"),
                _tag_state_event("$t2", "resolved"),
            ],
            _ROOM_B: [_tag_state_event("$t3", "private")],
        },
    )
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)

    rebuilt = await maybe_rebuild_tag_vocabulary(
        client,
        _ROOM_A,
        _config(),
        runtime_paths,
        now=now,
    )

    assert rebuilt is not None
    assert rebuilt.tags == (
        _TagUsage(tag="bug", count=2),
        _TagUsage(tag="docs", count=1),
    )
    client.room_get_state.assert_awaited_once_with(_ROOM_A)
    snapshot = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)
    assert snapshot is not None
    assert snapshot.built_at == now
    assert snapshot.tags == rebuilt.tags
    assert _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_B) is None


@pytest.mark.asyncio
async def test_maybe_rebuild_keeps_disjoint_room_vocabularies(tmp_path: Path) -> None:
    """Disjoint room snapshots never expose one room's tags to another."""
    client = _client_with_room_state(
        {
            _ROOM_A: [_tag_state_event("$a", "alpha")],
            _ROOM_B: [_tag_state_event("$b", "secret-beta")],
        },
    )
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)

    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, _config(), runtime_paths, now=now) is not None
    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_B, _config(), runtime_paths, now=now) is not None

    room_a = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)
    room_b = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_B)
    assert room_a is not None
    assert room_a.tags == (_TagUsage(tag="alpha", count=1),)
    assert room_b is not None
    assert room_b.tags == (_TagUsage(tag="secret-beta", count=1),)


@pytest.mark.asyncio
async def test_maybe_rebuild_persists_only_model_reproducible_top_tags(
    tmp_path: Path,
) -> None:
    """Snapshots keep only the top 20 tags that model output can preserve."""
    events = [_tag_state_event(f"$thread{i}", f"tag{i:02d}") for i in range(_VOCABULARY_TAG_LIMIT + 5)]
    events.append(_tag_state_event("$long", "x" * 26))
    client = _client_with_room_state({_ROOM_A: events})
    runtime_paths = _runtime_paths(tmp_path)

    assert (
        await maybe_rebuild_tag_vocabulary(
            client,
            _ROOM_A,
            _config(),
            runtime_paths,
            now=datetime(2026, 7, 12, 12, 0, tzinfo=UTC),
        )
        is not None
    )

    snapshot = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)
    assert snapshot is not None
    assert len(snapshot.tags) == _VOCABULARY_TAG_LIMIT
    assert snapshot.tags[-1].tag == "tag19"
    assert all(len(usage.tag) <= 25 for usage in snapshot.tags)


@pytest.mark.asyncio
async def test_maybe_rebuild_runs_once_per_room_boundary(tmp_path: Path) -> None:
    """A second same-day check for one room never touches Matrix."""
    client = _client_with_room_state({_ROOM_A: [_tag_state_event("$t1", "bug")]})
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)

    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, _config(), runtime_paths, now=now) is not None
    client.room_get_state.reset_mock()

    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, _config(), runtime_paths, now=now) is None
    client.room_get_state.assert_not_awaited()

    next_day = datetime(2026, 7, 13, 12, 0, tzinfo=UTC)
    assert (
        await maybe_rebuild_tag_vocabulary(
            client,
            _ROOM_A,
            _config(),
            runtime_paths,
            now=next_day,
        )
        is not None
    )
    client.room_get_state.assert_awaited_once_with(_ROOM_A)


@pytest.mark.asyncio
async def test_maybe_rebuild_trusts_fresh_room_snapshot_on_disk(tmp_path: Path) -> None:
    """A fresh room snapshot after restart suppresses Matrix aggregation."""
    client = _client_with_room_state({_ROOM_A: []})
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    _write_snapshot_file(
        runtime_paths,
        _ROOM_A,
        built_at=datetime(2026, 7, 12, 5, 0, tzinfo=UTC),
        tags=[{"tag": "bug", "count": 2}],
    )

    refresh = await maybe_rebuild_tag_vocabulary(
        client,
        _ROOM_A,
        _config(),
        runtime_paths,
        now=now,
    )
    assert refresh is not None
    client.room_get_state.assert_awaited_once_with(_ROOM_A)
    snapshot = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)
    assert snapshot is not None
    assert snapshot.tags == (_TagUsage(tag="bug", count=2),)


@pytest.mark.asyncio
async def test_failed_room_read_keeps_snapshot_and_backs_off(tmp_path: Path) -> None:
    """A failed room read publishes nothing and suppresses immediate retry storms."""
    client = AsyncMock()
    client.room_get_state = AsyncMock(return_value=object())
    runtime_paths = _runtime_paths(tmp_path)
    stale_time = datetime(2026, 7, 11, 5, 0, tzinfo=UTC)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    _write_snapshot_file(
        runtime_paths,
        _ROOM_A,
        built_at=stale_time,
        tags=[{"tag": "previous", "count": 2}],
    )

    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, _config(), runtime_paths, now=now) is None
    assert _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A) is not None
    client.room_get_state.reset_mock()
    retry_refresh = await maybe_rebuild_tag_vocabulary(
        client,
        _ROOM_A,
        _config(),
        runtime_paths,
        now=now + _REBUILD_FAILURE_RETRY_DELAY - timedelta(seconds=1),
    )
    assert retry_refresh is None
    client.room_get_state.assert_not_awaited()

    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse(
            events=[{"type": "m.room.create", "state_key": "", "content": {}}],
            room_id=_ROOM_A,
        ),
    )
    assert (
        await maybe_rebuild_tag_vocabulary(
            client,
            _ROOM_A,
            _config(),
            runtime_paths,
            now=now + _REBUILD_FAILURE_RETRY_DELAY,
        )
        is not None
    )


@pytest.mark.asyncio
async def test_confirmed_vocabulary_recovers_after_transient_state_error(tmp_path: Path) -> None:
    """An in-day failure withholds tags without losing a fresh snapshot that can be reverified."""
    paths = _runtime_paths(tmp_path)
    config = _config()
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    client = _client_with_room_state({_ROOM_A: [_tag_state_event("$root", "bug")]})
    snapshot = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now)
    assert snapshot is not None
    assert not claim_vocabulary_check(_ROOM_A, config, paths, now=now)

    read_state = client.room_get_state.side_effect
    client.room_get_state.side_effect = TimeoutError
    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now, return_verified=True) is None
    assert _load_tag_vocabulary_snapshot(paths, _ROOM_A) == snapshot

    client.room_get_state.side_effect = read_state
    retry = now + thread_tag_vocabulary._REBUILD_FAILURE_RETRY_DELAY + timedelta(seconds=1)
    assert (
        await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=retry, return_verified=True) == snapshot
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "timestamp", "event_id"),
    [
        ("joined", 10, "$policy"),
        ("invited", 10, "$policy"),
        ("shared", True, "$policy"),
        ("shared", None, "$policy"),
        ("shared", 10, None),
        ("shared", 10, True),
    ],
)
async def test_inaccessible_room_policy_clears_vocabulary(
    tmp_path: Path,
    visibility: str,
    timestamp: object,
    event_id: object,
) -> None:
    """Even a fresh disk snapshot cannot be reused for a restricted room or a malformed policy."""
    policy = {"type": "m.room.history_visibility", "state_key": "", "content": {"history_visibility": visibility}}
    if timestamp is not None:
        policy["origin_server_ts"] = timestamp
    if event_id is not None:
        policy["event_id"] = event_id
    client = _client_with_room_state({_ROOM_A: [policy, _tag_state_event("$old", "hidden")]})
    runtime_paths = _runtime_paths(tmp_path)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    _write_snapshot_file(runtime_paths, _ROOM_A, built_at=now, tags=[{"tag": "hidden", "count": 1}])

    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, _config(), runtime_paths, now=now) is None
    assert not _snapshot_file(runtime_paths, _ROOM_A).exists()
    assert not thread_tag_vocabulary._rebuild_retry_not_before
    client.room_get_state.assert_awaited_once_with(_ROOM_A)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_history", ["initial", "replaced", "unknown"])
async def test_public_vocabulary_counts_tags_only_under_the_current_policy(
    tmp_path: Path,
    policy_history: str,
) -> None:
    """Verify roots on rebuild in relaxed rooms and reuse only under the same policy event."""
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "event_id": "$policy",
        "origin_server_ts": 30,
        "content": {"history_visibility": "shared"},
    }
    state = [
        policy,
        {**_tag_state_event("$new", "pre-policy-tag"), "origin_server_ts": 20},
        {**_tag_state_event("$old", "pre-policy-root"), "origin_server_ts": 40},
        {**_tag_state_event("$new", "current"), "origin_server_ts": 40},
    ]
    if policy_history != "unknown":
        state.append({"type": "m.room.create", "state_key": "", "content": {}})
    if policy_history == "replaced":
        policy["unsigned"] = {"replaces_state": "$prior"}
    client = _client_with_room_state({_ROOM_A: state})
    client.room_get_event.side_effect = lambda _, event_id: nio.RoomGetEventResponse.from_dict(
        {
            "event_id": event_id,
            "sender": "@owner:localhost",
            "type": "m.room.message",
            "origin_server_ts": 20 if event_id == "$old" else 55,
            "content": {"msgtype": "m.text", "body": "root"},
        },
    )
    paths = _runtime_paths(tmp_path)
    config = _config()
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    snapshot = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now)

    assert snapshot is not None
    assert snapshot.tags == (_TagUsage("current", 1),)
    client.room_get_state.assert_awaited_once_with(_ROOM_A)
    assert client.room_get_event.await_count == 2

    # Pass 2 rechecks state, not the roots, even though today's background rebuild is confirmed.
    client.room_get_event.reset_mock()
    verified = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now, return_verified=True)
    assert verified == snapshot == _load_tag_vocabulary_snapshot(paths, _ROOM_A)
    assert snapshot.policy_event_id == "$policy"
    assert client.room_get_state.await_count == 2
    client.room_get_event.assert_not_awaited()

    # Rebuild under a different eligible policy using the full state already read.
    client.room_get_state.reset_mock()
    policy["event_id"] = "$other-policy"
    policy["origin_server_ts"] = 45
    state.append({**_tag_state_event("$new", "after-change"), "origin_server_ts": 50})
    rebuilt = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now, return_verified=True)
    assert rebuilt is not None
    assert rebuilt.policy_event_id == "$other-policy"
    assert rebuilt.tags == (_TagUsage("after-change", 1),)
    assert rebuilt == _load_tag_vocabulary_snapshot(paths, _ROOM_A)
    client.room_get_state.assert_awaited_once_with(_ROOM_A)


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild_visibility", ["shared", "joined"])
async def test_vocabulary_scopes_warm_reads_and_verifies_the_rebuild_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rebuild_visibility: str,
) -> None:
    """Revalidate only authorization when warm; use the combined response's policy to rebuild."""
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "event_id": "$intermediate-policy",
        "origin_server_ts": 30,
        "content": {"history_visibility": "shared"},
    }
    live_state = [
        {**_tag_state_event("$root", "old"), "origin_server_ts": 40},
        {**_tag_state_event("$root", "current"), "origin_server_ts": 60},
    ]
    client = _client_with_room_state({_ROOM_A: live_state})
    requests: list[tuple[str, ...]] = []

    async def read_filtered(_client: AsyncMock, room_id: str, types: tuple[str, ...]) -> nio.RoomGetStateResponse:
        requests.append(types)
        response = await client.room_get_state(room_id)
        events = [event for event in response.events if event["type"] in types]
        if types == AUTHORIZATION_STATE_TYPES and policy in events:
            live_state[-1] = {
                **policy,
                "event_id": "$rebuild-policy",
                "origin_server_ts": 50,
                "content": {"history_visibility": rebuild_visibility},
            }
        filtered = _RoomStateResponse(events=events, room_id=room_id)
        filtered.is_strict_filtered_state = True
        return filtered

    monkeypatch.setattr(type(client), "room_get_filtered_state", read_filtered, raising=False)
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        {
            "event_id": "$root",
            "sender": "@owner:localhost",
            "type": "m.room.message",
            "origin_server_ts": 55,
            "content": {"msgtype": "m.text", "body": "root"},
        },
    )
    paths, config = _runtime_paths(tmp_path), _config()
    now = datetime(2026, 7, 12, 12, 0, tzinfo=UTC)
    combined = (*AUTHORIZATION_STATE_TYPES, THREAD_TAGS_EVENT_TYPE)

    cold = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now)
    assert cold is not None
    assert cold.tags == (_TagUsage("current", 1), _TagUsage("old", 1))
    assert await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now, return_verified=True) == cold
    assert requests == [combined, AUTHORIZATION_STATE_TYPES]

    live_state.append(policy)
    rebuilt = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now, return_verified=True)
    assert requests == [combined, AUTHORIZATION_STATE_TYPES, AUTHORIZATION_STATE_TYPES, combined]
    assert _load_tag_vocabulary_snapshot(paths, _ROOM_A) == rebuilt
    if rebuild_visibility == "joined":
        assert rebuilt is None
        client.room_get_event.assert_not_awaited()
    else:
        assert rebuilt is not None
        assert rebuilt.policy_event_id == "$rebuild-policy"
        assert rebuilt.tags == (_TagUsage("current", 1),)
        stale = await maybe_rebuild_tag_vocabulary(client, _ROOM_A, config, paths, now=now + timedelta(days=1))
        assert stale is not None
        assert requests[4:] == [combined]


def _snapshot_with_n_tags(count: int) -> _TagVocabularySnapshot:
    return _TagVocabularySnapshot(
        built_at=datetime(2026, 7, 12, 5, 0, tzinfo=UTC),
        tags=tuple(_TagUsage(tag=f"tag{i:02d}", count=count - i) for i in range(count)),
    )


def test_format_with_counts_caps_at_limit() -> None:
    """Only the top ranked tags are offered for enrichment."""
    text = format_tag_vocabulary_with_counts(_snapshot_with_n_tags(_VOCABULARY_TAG_LIMIT + 5))
    assert len(text.splitlines()) == _VOCABULARY_TAG_LIMIT
    assert text.splitlines()[0] == "- tag00 (25)"


def test_format_with_counts_lists_ranked_tags() -> None:
    """The initial-enrichment prompt lists ranked tags with usage counts."""
    snapshot = _TagVocabularySnapshot(
        built_at=datetime(2026, 7, 12, 5, 0, tzinfo=UTC),
        tags=(_TagUsage(tag="bug", count=3), _TagUsage(tag="docs", count=1)),
    )

    assert format_tag_vocabulary_with_counts(snapshot) == "- bug (3)\n- docs (1)"


def test_format_with_counts_without_tags_falls_back() -> None:
    """An absent snapshot formats as the empty-vocabulary placeholder."""
    assert format_tag_vocabulary_with_counts(None) == "(no reusable short tags in use yet)"


def test_vocabulary_leaves_out_snoozed(tmp_path: Path) -> None:
    """Snoozed is lifecycle state and never reaches the model vocabulary."""
    runtime_paths = _runtime_paths(tmp_path)
    _write_snapshot_file(
        runtime_paths,
        _ROOM_A,
        built_at=datetime(2026, 7, 12, 5, 0, tzinfo=UTC),
        tags=[{"tag": "snoozed", "count": 5}, {"tag": "bug", "count": 3}],
    )

    snapshot = _load_tag_vocabulary_snapshot(runtime_paths, _ROOM_A)

    assert snapshot is not None
    assert snapshot.tags == (_TagUsage(tag="bug", count=3),)


async def _set_tags_if_empty_over(current_events: dict[str, dict[str, object]]) -> SetThreadTagsIfEmptyResult:
    """Run set_thread_tags_if_empty for one thread over the given tag state contents."""
    client = AsyncMock()
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        content={"users": {"@mindroom_general:localhost": 50}, "state_default": 50},
        event_type="m.room.power_levels",
        state_key="",
        room_id=_ROOM_A,
    )

    async def room_get_state(room_id: str) -> nio.RoomGetStateResponse:
        events = [
            {"type": THREAD_TAGS_EVENT_TYPE, "state_key": key, "content": content}
            for key, content in current_events.items()
        ]
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    async def room_put_state(**kwargs: object) -> nio.RoomPutStateResponse:
        current_events[kwargs["state_key"]] = kwargs["content"]  # type: ignore[index]
        return nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id=_ROOM_A)

    client.room_get_state.side_effect = room_get_state
    client.room_put_state.side_effect = room_put_state

    return await set_thread_tags_if_empty(
        client,
        _ROOM_A,
        "$root:localhost",
        ["bug"],
        set_by="@mindroom_general:localhost",
    )


def _tag_key(tag: str) -> str:
    return _tag_state_event("$root:localhost", tag)["state_key"]  # type: ignore[return-value]


@pytest.mark.asyncio
async def test_thread_with_only_a_snoozed_tag_still_gets_automatic_tags() -> None:
    """A snooze, set or removed, does not count as a manual tag for automatic tags."""
    snoozed = {
        "set_by": "@user:localhost",
        "set_at": "2026-07-01T00:00:00+00:00",
        "data": {"until": "2026-11-14T08:00:00+00:00"},
    }
    for content in (snoozed, {}):
        result = await _set_tags_if_empty_over({_tag_key("snoozed"): content})

        assert result.had_existing_tags is False
        assert result.applied_tags == ("bug",)


@pytest.mark.asyncio
async def test_resolved_thread_gets_no_automatic_tags() -> None:
    """A resolved thread keeps its tags, and a reopened one counts as manually tagged."""
    resolved = {"set_by": "@user:localhost", "set_at": "2026-07-01T00:00:00+00:00"}

    result = await _set_tags_if_empty_over({_tag_key("resolved"): resolved})
    assert result.had_existing_tags is True
    assert result.applied_tags == ()

    result = await _set_tags_if_empty_over({_tag_key("resolved"): {}})
    assert result.skipped_due_to_prior_mutation is True
    assert result.applied_tags == ()
