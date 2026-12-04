"""Tests for tool-managed external trigger store."""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import sqlite3
import stat
from contextlib import closing
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom import trigger_registry
from mindroom.config.main import Config
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import RuntimePaths, resolve_primary_runtime_paths
from mindroom.delivery_replay import DeliveryEventClaim, DeliveryReplayStoreError
from mindroom.external_triggers import store as trigger_store
from mindroom.external_triggers.auth import mint_trigger_capability
from mindroom.external_triggers.store import (
    ExternalTriggerDuplicateError,
    ExternalTriggerRecord,
    ExternalTriggerStore,
    ExternalTriggerStoreError,
    ExternalTriggerTarget,
    external_trigger_replay_store,
    heartbeat_activity_anchor,
    last_heartbeat_or_delivery_at,
    public_key_fingerprint,
)
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix.state import MatrixState
from mindroom.orchestration.storage_preparation import prepare_runtime_storage
from mindroom.reactive_triggers import store as reactive_trigger_store
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    ScriptCheckSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import (
    ReactiveTriggerDuplicateError,
    ReactiveTriggerStore,
    ReactiveTriggerStoreError,
    list_active_triggers_readonly,
)
from mindroom.trigger_registry import (
    LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME,
    TriggerRegistryError,
    has_applied_migration,
    legacy_external_triggers_path,
    migrate_legacy_external_triggers_if_present,
)
from tests.matrix_state_helpers import save_matrix_state

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_PUBLIC_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
_OWNER = "@owner:example.org"


def _runtime_paths(tmp_path: Path, *, server_name: str = "example.org") -> RuntimePaths:
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"MATRIX_HOMESERVER": f"https://{server_name}", "MATRIX_SERVER_NAME": server_name},
    )


def _config(
    *,
    administrators: list[str] | None = None,
    authorization_aliases: dict[str, list[str]] | None = None,
    bot_accounts: list[str] | None = None,
    mindroom_user: dict[str, str] | None = None,
    **policy_overrides: object,
) -> Config:
    return Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {
                "watcher": {
                    "display_name": "Watcher",
                    "model": "default",
                    "rooms": ["lobby"],
                    "access": {"users": [_OWNER]},
                },
            },
            "rooms": {"lobby": {"display_name": "Lobby"}},
            "triggers": policy_overrides,
            "bot_accounts": bot_accounts or [],
            "mindroom_user": mindroom_user,
            "administrators": [_OWNER] if administrators is None else administrators,
            "authorization": {"aliases": authorization_aliases or {}},
        },
    )


def _target(room_id: str = "lobby", agent: str = "watcher") -> ExternalTriggerTarget:
    return ExternalTriggerTarget(room_id=room_id, agent=agent)


def _create(
    store: ExternalTriggerStore,
    config: Config,
    trigger_id: str = "campground",
    *,
    heartbeat_interval_seconds: int | None = None,
) -> ExternalTriggerRecord:
    return store.create_record(
        trigger_id=trigger_id,
        owner_user_id=_OWNER,
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id="$thread",
        target=_target(),
        public_key=_PUBLIC_KEY,
        key_id="default",
        description="campground watcher",
        allowed_kinds=["campground.availability"],
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        config=config,
    )


def _create_capability(
    store: ExternalTriggerStore,
    config: Config,
    trigger_id: str = "callback_123",
) -> tuple[ExternalTriggerRecord, str]:
    token, token_hash = mint_trigger_capability()
    record = store.create_single_use_capability_record(
        trigger_id=trigger_id,
        owner_user_id=_OWNER,
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id="$thread",
        target=ExternalTriggerTarget(room_id="lobby", thread_id="$thread", agent="watcher"),
        capability_token_hash=token_hash,
        description="background task",
        allowed_kinds=["mindroom.callback.completed"],
        config=config,
    )
    return record, token


def test_target_rejects_thread_id_with_new_thread() -> None:
    """A trigger cannot both append to a thread and request a fresh thread."""
    with pytest.raises(ValidationError, match="thread_id and new_thread"):
        ExternalTriggerTarget(room_id="lobby", agent="watcher", thread_id="$thread", new_thread=True)


def test_create_record_assigns_uid_version_and_auth_epoch(tmp_path: Path) -> None:
    """Created records get a stable uid and first auth scope."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    record = _create(store, _config())

    assert record.uid
    assert record.version == 1
    assert record.auth_epoch == 1
    assert record.public_key_fingerprint.startswith("sha256:")


def test_create_single_use_capability_stores_only_token_hash(tmp_path: Path) -> None:
    """Capability triggers reuse trigger records without storing their bearer secret."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    record, token = _create_capability(store, _config())

    assert record.auth == "capability"
    assert record.delivery_mode == "single_use"
    assert record.expires_at == record.created_at + 86400
    assert record.key_id is None
    assert record.public_key is None
    assert record.capability_token_hash == hashlib.sha256(token.encode()).hexdigest()
    assert token.encode() not in store.db_path.read_bytes()


def test_expired_callbacks_are_absent_from_reads_delivery_and_owner_actions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The boundary is inclusive and does not depend on a cleanup pass."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    config = _config(callback_ttl_seconds=60)
    record, _ = _create_capability(store, config)
    trigger_id, expires_at = record.trigger_id, record.created_at + 60
    snapshot = store.delivery_snapshot(trigger_id, config=config, config_generation=1)
    assert snapshot is not None
    assert store.get_record(trigger_id, now=expires_at - 1) == record
    assert store.list_records(owner_user_id=_OWNER, now=expires_at - 1) == [record]

    monkeypatch.setattr(trigger_store, "time", SimpleNamespace(time=lambda: expires_at))
    assert store.get_record(trigger_id) is None
    assert store.list_records(owner_user_id=_OWNER) == []
    assert store.delivery_snapshot(trigger_id, config=config, config_generation=1) is None
    assert not store.is_current_replay_scope(trigger_id, snapshot.replay_scope)
    with pytest.raises(ExternalTriggerStoreError, match="not found"):
        store.set_enabled(trigger_id, enabled=False, actor_user_id=_OWNER, config=config)
    with pytest.raises(ExternalTriggerStoreError, match="not found"):
        store.delete_record(trigger_id, actor_user_id=_OWNER, config=config)
    assert store.get_record(trigger_id, now=expires_at - 1) == record
    assert store.prune_expired_single_use_and_list(now=expires_at) == []
    assert store.get_record(trigger_id, now=expires_at - 1) is None


def test_readonly_active_triggers_do_not_create_lock_file(tmp_path: Path) -> None:
    """Read an existing SQLite registry snapshot without creating sidecar files or pruning expired callbacks."""
    paths = _runtime_paths(tmp_path)
    store = ExternalTriggerStore(paths)
    config = _config()
    reusable = _create(store, config)
    callback, _ = _create_capability(store, config)
    assert callback.expires_at is not None
    original = store.db_path.read_bytes()
    sidecars = [
        store.db_path.with_name(f"{store.db_path.name}{suffix}") for suffix in ("-wal", "-shm", "-journal", ".lock")
    ]

    reactive_store = ReactiveTriggerStore(paths)
    watch = reactive_store.create_trigger(_reactive_record("watch_live", created_at=float(reusable.created_at)))
    original = store.db_path.read_bytes()

    reactive_before, active = list_active_triggers_readonly(paths, now_ms=(callback.expires_at - 1) * 1000)
    assert reactive_before == [watch]
    assert {record.trigger_id for record in active} == {reusable.trigger_id, callback.trigger_id}
    reactive_after, active_after = list_active_triggers_readonly(paths, now_ms=callback.expires_at * 1000)
    assert reactive_after == [watch]
    assert active_after == [reusable]
    assert all(not sidecar.exists() for sidecar in sidecars)
    assert store.db_path.read_bytes() == original


def test_insert_prunes_expired_callbacks_before_collision_and_quota_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired callbacks free both their ID and quota slot without a monitor tick."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    config = _config(max_triggers_per_owner=1, callback_ttl_seconds=60)
    record, _ = _create_capability(store, config)
    monkeypatch.setattr(trigger_store, "time", SimpleNamespace(time=lambda: record.created_at + 60))

    replacement = _create(store, config, trigger_id=record.trigger_id)

    assert store.list_records() == [replacement]
    assert replacement.uid != record.uid


def test_consume_single_use_deletes_only_matching_record(tmp_path: Path) -> None:
    """Consumption is bound to the immutable record uid from the delivery snapshot."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record, _token = _create_capability(store, _config())

    with pytest.raises(ExternalTriggerStoreError, match="changed"):
        store.consume_single_use(record.trigger_id, expected_uid="different")

    assert store.list_records() == [record]
    store.consume_single_use(record.trigger_id, expected_uid=record.uid)
    assert store.list_records() == []


def test_consumed_single_use_trigger_keeps_its_delivered_event_record(tmp_path: Path) -> None:
    """A duplicate that read the trigger before it was consumed is still answered as a duplicate."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    store = ExternalTriggerStore(runtime_paths)
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)
    record, _token = _create_capability(store, config)
    snapshot = store.delivery_snapshot(record.trigger_id, config=config, config_generation=1)
    assert snapshot is not None

    claim = replay_store.claim_event_id(snapshot.replay_scope, record.uid, now=1_000, ttl_seconds=300)
    assert claim is DeliveryEventClaim.FRESH
    replay_store.mark_event_delivered(snapshot.replay_scope, record.uid, now=1_000, ttl_seconds=300)
    store.consume_single_use(record.trigger_id, expected_uid=record.uid)

    original_db = store.db_path.read_bytes()
    assert store.prune_expired_single_use_and_list() == []
    assert store.db_path.read_bytes() == original_db
    duplicate_claim = replay_store.claim_event_id(snapshot.replay_scope, record.uid, now=1_001, ttl_seconds=300)
    assert duplicate_claim is DeliveryEventClaim.DELIVERED


def test_capability_trigger_cannot_rotate_signing_key(tmp_path: Path) -> None:
    """Bearer-authenticated triggers do not expose irrelevant key rotation."""
    config = _config()
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record, _token = _create_capability(store, config)

    with pytest.raises(ExternalTriggerStoreError, match="ed25519"):
        store.rotate_key(
            record.trigger_id,
            public_key=_PUBLIC_KEY,
            key_id="rotated",
            actor_user_id=_OWNER,
            config=config,
        )


def test_trigger_id_must_be_route_safe(tmp_path: Path) -> None:
    """Trigger ids must be safe path components."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    with pytest.raises(ExternalTriggerStoreError, match="trigger_id"):
        _create(store, _config(), trigger_id="../bad")


def test_quota_checked_under_lock(tmp_path: Path) -> None:
    """Owner quota is enforced during the locked write."""
    config = _config(max_triggers_per_owner=1)
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    _create(store, config, trigger_id="one")

    with pytest.raises(ExternalTriggerStoreError, match="quota"):
        _create(store, config, trigger_id="two")


def test_rotate_key_increments_auth_epoch(tmp_path: Path) -> None:
    """Key rotation advances both record version and auth epoch."""
    config = _config()
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, config)

    rotated = store.rotate_key(
        record.trigger_id,
        public_key="AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=",
        key_id="rotated",
        actor_user_id=_OWNER,
        config=config,
    )

    assert rotated.version == record.version + 1
    assert rotated.auth_epoch == record.auth_epoch + 1
    assert rotated.key_id == "rotated"


def test_rotate_and_delete_drop_replay_records_of_scopes_that_can_no_longer_authenticate(tmp_path: Path) -> None:
    """A rotated or deleted trigger keeps no replay records outside its current scope's limits."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    store = ExternalTriggerStore(runtime_paths)
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)
    replay_dir = runtime_paths.control_state_root / "external_triggers" / "replay"
    rotating = _create(store, config, trigger_id="rotating")
    kept = _create(store, config, trigger_id="kept")
    for record in (rotating, kept):
        assert replay_store.claim_nonce(f"{record.uid}:1", "nonce-1", now=1_000, ttl_seconds=300)
        assert replay_store.claim_event_id(f"{record.uid}:1", "event-1", now=1_000, ttl_seconds=300)

    store.rotate_key(
        rotating.trigger_id,
        public_key="AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=",
        key_id="rotated",
        actor_user_id=_OWNER,
        config=config,
    )

    kept_stem = hashlib.sha256(f"{kept.uid}:1".encode()).hexdigest()
    assert sorted(path.name for path in replay_dir.iterdir()) == [f"{kept_stem}.json", f"{kept_stem}.json.lock"]
    assert not replay_store.claim_nonce(f"{kept.uid}:1", "nonce-1", now=1_001, ttl_seconds=300)

    store.delete_record(kept.trigger_id, actor_user_id=_OWNER, config=config)

    assert list(replay_dir.iterdir()) == []


def test_metadata_update_increments_version_not_auth_epoch(tmp_path: Path) -> None:
    """Metadata updates should not invalidate replay scope."""
    config = _config()
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, config)

    disabled = store.set_enabled(record.trigger_id, enabled=False, actor_user_id=_OWNER, config=config)

    assert disabled.version == record.version + 1
    assert disabled.auth_epoch == record.auth_epoch
    assert disabled.enabled is False


def test_delete_recreate_gets_new_uid(tmp_path: Path) -> None:
    """Deleting and recreating a trigger id should produce a new uid."""
    config = _config()
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    first = _create(store, config)

    store.delete_record(first.trigger_id, actor_user_id=_OWNER, config=config)
    second = _create(store, config)

    assert second.uid != first.uid


def test_delivery_snapshot_freezes_record_and_config_generation(tmp_path: Path) -> None:
    """Delivery snapshots cap record limits against current policy."""
    config = _config(
        default_replay_window_seconds=120,
        max_replay_window_seconds=120,
        default_max_body_bytes=4096,
        max_body_bytes=4096,
    )
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = store.create_record(
        trigger_id="campground",
        owner_user_id=_OWNER,
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id=None,
        target=_target(),
        public_key=_PUBLIC_KEY,
        replay_window_seconds=300,
        max_body_bytes=65536,
        config=config,
    )

    snapshot = store.delivery_snapshot(record.trigger_id, config=config, config_generation=42)

    assert snapshot is not None
    assert snapshot.config_generation == 42
    assert snapshot.replay_scope == f"{record.uid}:{record.auth_epoch}"
    assert snapshot.replay_window_seconds == 120
    assert snapshot.max_body_bytes == 4096
    assert snapshot.resolved_room_id == "lobby"


def test_store_rejects_unknown_target(tmp_path: Path) -> None:
    """Trigger targets must reference configured agents or teams."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    with pytest.raises(ExternalTriggerStoreError, match="unknown"):
        store.create_record(
            trigger_id="campground",
            owner_user_id=_OWNER,
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(agent="missing"),
            public_key=_PUBLIC_KEY,
            config=_config(),
        )


def test_store_rejects_unconfigured_target_room(tmp_path: Path) -> None:
    """Trigger target rooms must already be configured for the target entity."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    with pytest.raises(ExternalTriggerStoreError, match="must already be configured for the target entity"):
        store.create_record(
            trigger_id="campground",
            owner_user_id=_OWNER,
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(room_id="!other:example.org"),
            public_key=_PUBLIC_KEY,
            config=_config(),
        )


@pytest.mark.parametrize(
    ("room_id", "rooms"),
    [("#ideas:other.org", ["lobby", "#ideas:other.org"]), ("#lobby:other.org", ["lobby"])],
    ids=["configured-outside-alias", "managed-localpart-on-another-server"],
)
def test_store_rejects_a_target_alias_that_names_no_room(tmp_path: Path, room_id: str, rooms: list[str]) -> None:
    """Delivery reads the room through MindRoom's record, so a target alias it cannot map is refused at creation."""
    config = _config()
    config.agents["watcher"].rooms = rooms
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    with pytest.raises(ExternalTriggerStoreError, match="target room must be a room key MindRoom manages"):
        store.create_record(
            trigger_id="campground",
            owner_user_id=_OWNER,
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(room_id=room_id),
            public_key=_PUBLIC_KEY,
            config=config,
        )


def test_store_delivers_a_target_given_by_the_full_alias_mindroom_gives_its_room(tmp_path: Path) -> None:
    """The managed room's full alias is accepted and delivered to the room MindRoom recorded for it."""
    runtime_paths = _runtime_paths(tmp_path)
    matrix_state = MatrixState()
    matrix_state.add_room("lobby", "!lobby:example.org", "#lobby:example.org", "Lobby")
    save_matrix_state(matrix_state, runtime_paths)
    config = _config()
    store = ExternalTriggerStore(runtime_paths)
    record = store.create_record(
        trigger_id="campground",
        owner_user_id=_OWNER,
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id=None,
        target=_target(room_id="#lobby:example.org"),
        public_key=_PUBLIC_KEY,
        config=config,
    )

    snapshot = store.delivery_snapshot(record.trigger_id, config=config, config_generation=1)

    assert snapshot is not None
    assert snapshot.resolved_room_id == "!lobby:example.org"


def test_store_accepts_federated_owner_with_managed_localpart(tmp_path: Path) -> None:
    """Human owners on other homeservers should not collide with local bot localparts."""
    runtime_paths = _runtime_paths(tmp_path, server_name="example.org")
    store = ExternalTriggerStore(runtime_paths)

    record = store.create_record(
        trigger_id="campground",
        owner_user_id="@mindroom_watcher:other.org",
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id=None,
        target=_target(),
        public_key=_PUBLIC_KEY,
        config=_config(),
    )

    assert record.owner_user_id == "@mindroom_watcher:other.org"


def test_store_rejects_local_generated_managed_owner_before_account_exists(tmp_path: Path) -> None:
    """Predictable local managed-account IDs cannot own trigger records before state exists."""
    runtime_paths = _runtime_paths(tmp_path, server_name="example.org")
    store = ExternalTriggerStore(runtime_paths)

    with pytest.raises(ExternalTriggerStoreError, match="human requester"):
        store.create_record(
            trigger_id="campground",
            owner_user_id="@mindroom_watcher:example.org",
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(),
            public_key=_PUBLIC_KEY,
            config=_config(),
        )


def test_store_rejects_persisted_managed_account_owner(tmp_path: Path) -> None:
    """Persisted managed Matrix accounts cannot own trigger records."""
    runtime_paths = _runtime_paths(tmp_path, server_name="example.org")
    matrix_state = MatrixState()
    matrix_state.add_account(
        managed_account_key("watcher"),
        username="custom_watcher",
        password="secret",  # noqa: S106 - test Matrix state fixture only.
        domain="example.org",
    )
    save_matrix_state(matrix_state, runtime_paths)
    store = ExternalTriggerStore(runtime_paths)

    with pytest.raises(ExternalTriggerStoreError, match="human requester"):
        store.create_record(
            trigger_id="campground",
            owner_user_id="@custom_watcher:example.org",
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(),
            public_key=_PUBLIC_KEY,
            config=_config(),
        )


def test_store_rejects_configured_bot_account_owner(tmp_path: Path) -> None:
    """Configured bot accounts cannot own trigger records."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    with pytest.raises(ExternalTriggerStoreError, match="human requester"):
        store.create_record(
            trigger_id="campground",
            owner_user_id="@bridgebot:example.org",
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(),
            public_key=_PUBLIC_KEY,
            config=_config(bot_accounts=["@bridgebot:example.org"]),
        )


def test_store_rejects_local_mindroom_user_but_allows_federated_same_localpart(tmp_path: Path) -> None:
    """Only the local MindRoom user localpart is reserved."""
    runtime_paths = _runtime_paths(tmp_path, server_name="example.org")
    config = _config(mindroom_user={"username": "mindroom_user"})
    store = ExternalTriggerStore(runtime_paths)

    with pytest.raises(ExternalTriggerStoreError, match="human requester"):
        store.create_record(
            trigger_id="local",
            owner_user_id="@mindroom_user:example.org",
            created_by_agent_name="watcher",
            created_in_room_id="!room:example.org",
            created_in_thread_id=None,
            target=_target(),
            public_key=_PUBLIC_KEY,
            config=config,
        )

    record = store.create_record(
        trigger_id="federated",
        owner_user_id="@mindroom_user:other.org",
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id=None,
        target=_target(),
        public_key=_PUBLIC_KEY,
        config=config,
    )

    assert record.owner_user_id == "@mindroom_user:other.org"


def test_record_store_write_failure_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite write failures surface through the typed store-unavailable error."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    def raise_disk_full(_db_path: Path) -> sqlite3.Connection:
        msg = "disk full"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr(trigger_registry, "connect_trigger_registry", raise_disk_full)

    with pytest.raises(ExternalTriggerStoreError, match="unavailable"):
        _create(store, _config())


def test_replay_cleanup_oserror_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed replay cleanup after a record write surfaces through the typed store error."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    store = ExternalTriggerStore(runtime_paths)
    record = _create(store, config)
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)
    assert replay_store.claim_nonce(f"{record.uid}:1", "nonce-1", now=1_000, ttl_seconds=300)
    replay_dir = runtime_paths.control_state_root / "external_triggers" / "replay"
    original_unlink = type(replay_dir).unlink

    def unlink(path: Path, *args: object, **kwargs: object) -> None:
        if path.parent == replay_dir:
            msg = "permission denied"
            raise OSError(msg)
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(replay_dir), "unlink", unlink)

    with pytest.raises(ExternalTriggerStoreError, match="unavailable"):
        store.delete_record(record.trigger_id, actor_user_id=_OWNER, config=config)


def test_corrupt_record_store_fails_closed(tmp_path: Path) -> None:
    """A corrupt SQLite registry file should not be treated as an empty trigger store."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    store.db_path.parent.mkdir(parents=True, exist_ok=True)
    store.db_path.write_text("{not a sqlite database", encoding="utf-8")

    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        store.list_records()


@pytest.mark.parametrize("allowed_kinds", [42, [42]])
def test_record_store_invalid_allowed_kinds_type_fails_closed(tmp_path: Path, allowed_kinds: object) -> None:
    """Corrupt allowed_kinds payloads in SQLite should map to the invalid-store boundary."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, _config())
    corrupted = record.model_dump(mode="json")
    corrupted["allowed_kinds"] = allowed_kinds
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "UPDATE direct_triggers SET record_json = ? WHERE trigger_id = ?",
            (json.dumps(corrupted), record.trigger_id),
        )

    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        store.list_records()


def test_record_store_read_oserror_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot read failures map to the same store error for read and readonly paths."""
    paths = _runtime_paths(tmp_path)
    store = ExternalTriggerStore(paths)
    _create(store, _config())

    def raise_permission_denied(_db_path: Path, **_kwargs: object) -> sqlite3.Connection:
        msg = "permission denied"
        raise OSError(msg)

    monkeypatch.setattr(trigger_registry, "connect_trigger_registry", raise_permission_denied)
    monkeypatch.setattr(trigger_registry, "connect_trigger_registry_readonly", raise_permission_denied)

    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        store.list_records()
    with pytest.raises(ReactiveTriggerStoreError, match="active triggers"):
        list_active_triggers_readonly(paths, now_ms=1000)


def test_non_owner_cannot_modify_trigger_but_admin_can(tmp_path: Path) -> None:
    """Record mutation requires trigger ownership or configured trigger admin."""
    config = _config(admin_users=["@admin:example.org"])
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, config)

    with pytest.raises(ExternalTriggerStoreError, match="owner"):
        store.set_enabled(record.trigger_id, enabled=False, actor_user_id="@other:example.org", config=config)

    updated = store.set_enabled(record.trigger_id, enabled=False, actor_user_id="@admin:example.org", config=config)

    assert updated.enabled is False


def test_platform_admin_alias_can_modify_another_owners_trigger(tmp_path: Path) -> None:
    """Stored trigger mutation must honor aliased platform-administrator authority."""
    platform_admin = "@platform-admin:example.org"
    platform_admin_alias = "@bridge-platform-admin:example.org"
    config = _config(
        administrators=[_OWNER, platform_admin],
        authorization_aliases={platform_admin: [platform_admin_alias]},
    )
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, config)

    updated = store.set_enabled(
        record.trigger_id,
        enabled=False,
        actor_user_id=platform_admin_alias,
        config=config,
    )

    assert updated.enabled is False


def _openssh_public_key(raw_key: bytes, comment: str = "user@host") -> str:
    blob = b"\x00\x00\x00\x0bssh-ed25519" + len(raw_key).to_bytes(4, "big") + raw_key
    return f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} {comment}"


def _pem_public_key(raw_key: bytes) -> str:
    der = bytes.fromhex("302a300506032b6570032100") + raw_key
    body = base64.encodebytes(der).decode("ascii")
    return f"-----BEGIN PUBLIC KEY-----\n{body}-----END PUBLIC KEY-----\n"


def test_public_key_fingerprint_accepts_all_ed25519_encodings() -> None:
    """Raw base64, OpenSSH, bare OpenSSH blob, and PEM keys normalize to the same key bytes."""
    raw_key = bytes(range(32))
    raw_b64 = base64.b64encode(raw_key).decode("ascii")
    openssh = _openssh_public_key(raw_key)
    bare_blob = openssh.split()[1]
    pem = _pem_public_key(raw_key)

    fingerprints = {public_key_fingerprint(key) for key in (raw_b64, openssh, bare_blob, pem)}
    assert len(fingerprints) == 1
    assert fingerprints.pop() == f"sha256:{hashlib.sha256(raw_key).hexdigest()}"


def test_create_record_normalizes_openssh_public_key(tmp_path: Path) -> None:
    """OpenSSH-format keys are stored as canonical base64 of the raw 32 key bytes."""
    raw_key = bytes(range(32))
    store = ExternalTriggerStore(_runtime_paths(tmp_path))

    record = store.create_record(
        trigger_id="openssh",
        owner_user_id=_OWNER,
        created_by_agent_name="watcher",
        created_in_room_id="!room:example.org",
        created_in_thread_id=None,
        target=_target(),
        public_key=_openssh_public_key(raw_key),
        config=_config(),
    )

    assert record.public_key == base64.b64encode(raw_key).decode("ascii")
    assert record.public_key_fingerprint == f"sha256:{hashlib.sha256(raw_key).hexdigest()}"


def test_rotate_key_accepts_pem_public_key(tmp_path: Path) -> None:
    """PEM SubjectPublicKeyInfo keys are accepted and normalized on rotation."""
    config = _config()
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    _create(store, config)
    raw_key = bytes(reversed(range(32)))

    rotated = store.rotate_key(
        "campground",
        public_key=_pem_public_key(raw_key),
        key_id="rotated",
        actor_user_id=_OWNER,
        config=config,
    )

    assert rotated.public_key == base64.b64encode(raw_key).decode("ascii")
    assert rotated.public_key_fingerprint == f"sha256:{hashlib.sha256(raw_key).hexdigest()}"


def test_public_key_rejects_undecodable_material() -> None:
    """Keys in no accepted encoding fail with a format-listing error."""
    with pytest.raises(ExternalTriggerStoreError, match=r"raw base64 .* OpenSSH .* PEM"):
        public_key_fingerprint("not a key")

    with pytest.raises(ExternalTriggerStoreError, match=r"raw base64 .* OpenSSH .* PEM"):
        public_key_fingerprint(base64.b64encode(b"too short").decode("ascii"))

    with pytest.raises(ExternalTriggerStoreError, match=r"raw base64 .* OpenSSH .* PEM"):
        public_key_fingerprint("ssh-rsa AAAAB3NzaC1yc2E= user@host")


_PLATFORM_ADMIN = "@platform-admin:example.org"
_TRIGGER_ADMIN = "@trigger-admin:example.org"
_CO_OWNER = "@co-owner:example.org"
_CREATED_ROOM = "!created:example.org"


def _generated_agents_config(runtime_paths: RuntimePaths) -> Config:
    """A shared agent, the owner's personal agent, an agent it created for the owner, and a team with the personal one."""
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="mind",
                user_id=_OWNER,
                username="owner",
                agent_name="mind_owner",
                matrix_username=None,
                user_display_name="Owner",
                source_room_id="!lobby:example.org",
            ),
        ],
        created=[
            CreatedAgentEntry(
                agent_name="watcher_helper",
                creator="watcher",
                owner=_OWNER,
                co_owners=[_CO_OWNER],
                edits=GeneratedAgentEdits(display_name="Helper"),
            ),
        ],
    )
    roster_path = personal_agent_roster_path(runtime_paths)
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    roster_path.write_text(roster.model_dump_json(), encoding="utf-8")
    data = _config(administrators=[_PLATFORM_ADMIN], admin_users=[_TRIGGER_ADMIN]).model_dump(exclude_unset=True)
    data["agents"]["watcher"]["created_agents_per_owner"] = 1
    data["personal_agents"] = {"mind": {"agent": {"display_name": "Mind", "model": "default", "rooms": ["lobby"]}}}
    data["teams"] = {"crew": {"display_name": "Crew", "role": "Crew", "agents": ["mind_owner"], "rooms": ["lobby"]}}
    return validate_config_with_runtime(data, runtime_paths)


def _create_for(
    store: ExternalTriggerStore,
    config: Config,
    agent: str,
    *,
    owner_user_id: str = _OWNER,
) -> ExternalTriggerRecord:
    """Create a signed trigger for ``agent``; a created agent's trigger targets the room it was made in."""
    room_id = _CREATED_ROOM if agent == "watcher_helper" else "lobby"
    return store.create_record(
        trigger_id=f"{agent}_trigger",
        owner_user_id=owner_user_id,
        created_by_agent_name=agent,
        created_in_room_id=_CREATED_ROOM,
        created_in_thread_id=None,
        target=_target(room_id=room_id, agent=agent),
        public_key=_PUBLIC_KEY,
        key_id="default",
        config=config,
    )


@pytest.mark.parametrize("agent", ["mind_owner", "watcher_helper", "crew"])
def test_only_the_owner_rotates_the_key_of_a_generated_agent_s_trigger(tmp_path: Path, agent: str) -> None:
    """Administrators keep disabling and deleting such a trigger, but only its owner may change its key."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _generated_agents_config(runtime_paths)
    store = ExternalTriggerStore(runtime_paths)
    record = _create_for(store, config, agent)

    for admin in (_PLATFORM_ADMIN, _TRIGGER_ADMIN):
        with pytest.raises(ExternalTriggerStoreError, match="only its owner"):
            store.rotate_key(
                record.trigger_id,
                public_key=_PUBLIC_KEY,
                key_id="admin",
                actor_user_id=admin,
                config=config,
            )
        assert not store.set_enabled(record.trigger_id, enabled=False, actor_user_id=admin, config=config).enabled
    rotated = store.rotate_key(
        record.trigger_id,
        public_key=_PUBLIC_KEY,
        key_id="mine",
        actor_user_id=_OWNER,
        config=config,
    )
    assert rotated.key_id == "mine"
    store.delete_record(record.trigger_id, actor_user_id=_TRIGGER_ADMIN, config=config)
    assert store.list_records() == []


def test_a_co_owner_rotates_the_key_of_their_own_trigger_for_a_created_agent(tmp_path: Path) -> None:
    """A co-owner's trigger is theirs to rotate, like the owner's."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _generated_agents_config(runtime_paths)
    store = ExternalTriggerStore(runtime_paths)
    record = _create_for(store, config, "watcher_helper", owner_user_id=_CO_OWNER)

    rotated = store.rotate_key(
        record.trigger_id,
        public_key=_PUBLIC_KEY,
        key_id="mine",
        actor_user_id=_CO_OWNER,
        config=config,
    )

    assert rotated.key_id == "mine"


def test_administrators_still_rotate_the_key_of_a_shared_agent_s_trigger(tmp_path: Path) -> None:
    """A trigger for a shared agent keeps its administrators' key rotation."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _generated_agents_config(runtime_paths)
    store = ExternalTriggerStore(runtime_paths)
    record = _create_for(store, config, "watcher")

    for admin in (_PLATFORM_ADMIN, _TRIGGER_ADMIN):
        rotated = store.rotate_key(
            record.trigger_id,
            public_key=_PUBLIC_KEY,
            key_id=admin,
            actor_user_id=admin,
            config=config,
        )
        assert rotated.key_id == admin


def test_an_administrator_owner_rotates_their_trigger_for_a_personal_agent_through_a_bridge_alias(
    tmp_path: Path,
) -> None:
    """The owner check matches the owner's bridge aliases, like the administrator check."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _generated_agents_config(runtime_paths)
    config.administrators = [_OWNER]
    config.authorization.aliases = {_OWNER: ["@bridge-owner:example.org"]}
    store = ExternalTriggerStore(runtime_paths)
    record = _create_for(store, config, "mind_owner")

    rotated = store.rotate_key(
        record.trigger_id,
        public_key=_PUBLIC_KEY,
        key_id="bridge",
        actor_user_id="@bridge-owner:example.org",
        config=config,
    )

    assert rotated.key_id == "bridge"


def test_legacy_record_without_activity_fields_loads(tmp_path: Path) -> None:
    """Legacy JSON records without activity or expiry fields import cleanly and remain unarmed."""
    seed_store = ExternalTriggerStore(_runtime_paths(tmp_path / "seed"))
    record = _create(seed_store, _config(), trigger_id="deploy")
    callback, _ = _create_capability(seed_store, _config())
    raw: dict[str, object] = {
        "version": 1,
        "triggers": {
            record.trigger_id: record.model_dump(mode="json"),
            callback.trigger_id: callback.model_dump(mode="json"),
        },
    }
    raw_triggers = raw["triggers"]
    assert isinstance(raw_triggers, dict)
    raw_triggers[callback.trigger_id].pop("expires_at")
    for field in ("last_fired_at", "heartbeat_interval_seconds", "last_heartbeat_at", "heartbeat_alerted_at"):
        raw_triggers["deploy"].pop(field)

    runtime_paths = _runtime_paths(tmp_path / "live")
    assert runtime_paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(runtime_paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps(raw), encoding="utf-8")
    store = ExternalTriggerStore(runtime_paths)

    loaded = store.get_record("deploy")
    assert loaded is not None
    legacy_callback = store.get_record(callback.trigger_id, now=callback.created_at + 86401)
    assert legacy_callback is not None
    assert legacy_callback.expires_at is None
    assert loaded.heartbeat_interval_seconds is None
    assert loaded.heartbeat_alerted_at is None
    assert last_heartbeat_or_delivery_at(loaded) is None
    assert heartbeat_activity_anchor(loaded) == loaded.updated_at

    store.record_fired("deploy", expected_uid="stale-uid", fired_at=1_764_000_000)
    still_unset = store.get_record("deploy")
    assert still_unset is not None
    assert still_unset.last_fired_at is None

    store.record_fired("deploy", expected_uid=record.uid, fired_at=1_764_000_100)
    updated = store.get_record("deploy")
    assert updated is not None
    assert updated.last_fired_at == 1_764_000_100


def test_heartbeat_activity_clears_alert_and_invalidates_stale_anchors(tmp_path: Path) -> None:
    """A stale scan cannot mark current activity as quiet; either activity type resets the alert."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    record = _create(store, _config(), heartbeat_interval_seconds=60)
    trigger_id, uid, anchor = record.trigger_id, record.uid, record.updated_at

    assert not store.mark_heartbeat_alerted(
        trigger_id,
        expected_uid="stale",
        expected_anchor=anchor,
        alerted_at=anchor + 90,
    )
    assert store.mark_heartbeat_alerted(trigger_id, expected_uid=uid, expected_anchor=anchor, alerted_at=anchor + 90)
    assert not store.mark_heartbeat_alerted(
        trigger_id,
        expected_uid=uid,
        expected_anchor=anchor,
        alerted_at=anchor + 91,
    )
    assert not store.record_heartbeat(trigger_id, expected_uid="stale", heartbeat_at=anchor + 100)
    assert store.record_heartbeat(trigger_id, expected_uid=uid, heartbeat_at=anchor + 100)
    assert not store.mark_heartbeat_alerted(
        trigger_id,
        expected_uid=uid,
        expected_anchor=anchor,
        alerted_at=anchor + 101,
    )
    assert store.get_record(trigger_id) == record.model_copy(update={"last_heartbeat_at": anchor + 100})

    assert store.mark_heartbeat_alerted(
        trigger_id,
        expected_uid=uid,
        expected_anchor=anchor + 100,
        alerted_at=anchor + 190,
    )
    assert store.record_fired(trigger_id, expected_uid=uid, fired_at=anchor + 200)
    updated = store.get_record(trigger_id)
    assert updated == record.model_copy(update={"last_heartbeat_at": anchor + 100, "last_fired_at": anchor + 200})
    assert updated is not None
    assert last_heartbeat_or_delivery_at(updated) == anchor + 200


def test_heartbeat_management_resets_alert(tmp_path: Path) -> None:
    """Only disabling the trigger or removing its heartbeat interval resets the alert."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    alias = "@bridge-owner:example.org"
    config = _config(authorization_aliases={_OWNER: [alias]}, administrators=[])
    record = _create(store, config, heartbeat_interval_seconds=60)
    trigger_id, uid = record.trigger_id, record.uid

    def mark(current: ExternalTriggerRecord) -> int:
        anchor = heartbeat_activity_anchor(current)
        alerted_at = anchor + 150
        assert store.mark_heartbeat_alerted(trigger_id, expected_uid=uid, expected_anchor=anchor, alerted_at=alerted_at)
        return alerted_at

    alerted_at = mark(record)
    rotated = store.rotate_key(trigger_id, public_key=_PUBLIC_KEY, key_id="next", actor_user_id=_OWNER, config=config)
    assert rotated.heartbeat_alerted_at == alerted_at
    still_enabled = store.set_enabled(trigger_id, enabled=True, actor_user_id=_OWNER, config=config)
    assert still_enabled.heartbeat_alerted_at == alerted_at
    assert still_enabled.version == rotated.version + 1
    reapplied = store.update_heartbeat(trigger_id, heartbeat_interval_seconds=60, actor_user_id=alias, config=config)
    assert reapplied.heartbeat_alerted_at == alerted_at
    assert reapplied.version == still_enabled.version + 1
    updated = store.update_heartbeat(trigger_id, heartbeat_interval_seconds=120, actor_user_id=alias, config=config)
    assert updated.heartbeat_alerted_at == alerted_at
    assert updated.heartbeat_interval_seconds == 120
    assert updated.version == reapplied.version + 1

    disabled = store.set_enabled(trigger_id, enabled=False, actor_user_id=_OWNER, config=config)
    assert disabled.heartbeat_alerted_at is None
    assert not store.record_heartbeat(trigger_id, expected_uid=uid, heartbeat_at=disabled.updated_at + 1)
    assert store.get_record(trigger_id) == disabled

    enabled = store.set_enabled(trigger_id, enabled=True, actor_user_id=_OWNER, config=config)
    assert enabled.heartbeat_alerted_at is None
    mark(enabled)
    disarmed = store.update_heartbeat(trigger_id, heartbeat_interval_seconds=None, actor_user_id=alias, config=config)
    assert disarmed.heartbeat_interval_seconds is None
    assert disarmed.heartbeat_alerted_at is None
    assert store.get_record(trigger_id) == disarmed


@pytest.mark.parametrize("interval", [False, 60.0, 29, 604801])
def test_store_validates_heartbeat_interval_on_update(tmp_path: Path, interval: int) -> None:
    """Updates validate instead of accepting Pydantic's unvalidated model copy."""
    store = ExternalTriggerStore(_runtime_paths(tmp_path))
    config = _config()
    record = _create(store, config)
    with pytest.raises(ValidationError, match="heartbeat_interval_seconds"):
        store.update_heartbeat(
            record.trigger_id,
            heartbeat_interval_seconds=interval,
            actor_user_id=_OWNER,
            config=config,
        )
    assert store.get_record(record.trigger_id) == record


def _reactive_record(
    trigger_id: str,
    *,
    owner_user_id: str = _OWNER,
    created_at: float = 1_764_000_000.0,
) -> ReactiveTriggerRecord:
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        rule_uid=f"rule-{trigger_id}",
        owner_user_id=owner_user_id,
        description=f"watch {trigger_id}",
        source=RoomMessageSourceSpec(room_id="!room:example.org"),
        target=TriggerTargetSpec(
            room_id="!room:example.org",
            thread_id="$thread",
            agent="watcher",
            prompt="handle event",
        ),
        created_at=created_at,
        updated_at=created_at,
    )


def test_legacy_json_import_preserves_state_and_is_idempotent(tmp_path: Path) -> None:
    """One-time legacy JSON import preserves direct URLs and atomically re-keys safe colliding reactive rules."""
    seed_store = ExternalTriggerStore(_runtime_paths(tmp_path / "seed"))
    seed_config = _config(callback_ttl_seconds=600)
    ed25519_base = _create(seed_store, seed_config, trigger_id="deploy_hook", heartbeat_interval_seconds=60)
    ed25519_record = ed25519_base.model_copy(
        update={
            "version": 4,
            "auth_epoch": 3,
            "last_fired_at": 1_764_000_010,
            "last_heartbeat_at": 1_764_000_020,
            "heartbeat_alerted_at": 1_764_000_090,
        },
    )
    callback_record, _token = _create_capability(seed_store, seed_config, trigger_id="cb_once")
    colliding_direct = _create(seed_store, seed_config, trigger_id="slack_watch_shared")

    live_paths = _runtime_paths(tmp_path / "live")
    assert live_paths.control_state_root is not None
    reactive_store = ReactiveTriggerStore(live_paths)
    slack_rule = ReactiveTriggerRecord(
        trigger_id="slack_watch_shared",
        owner_user_id=_OWNER,
        source=ExternalEventSourceSpec(source_id="slack", kind="message", source_origin="registered"),
        target=TriggerTargetSpec(
            room_id="!room:example.org",
            new_thread=True,
            thread_key_from_event=True,
            agent="watcher",
            prompt="handle slack",
        ),
        created_at=1_764_000_000.0,
        updated_at=1_764_000_000.0,
    )
    reactive_existing = reactive_store.create_trigger(slack_rule)
    event = TriggerEvent(
        source_type="external_event",
        source_id="slack",
        kind="message",
        event_id="T1:C1:1700.1",
        timestamp=1_764_000_050.0,
        room_id="!room:example.org",
        summary="Slack ping",
    )
    assert reactive_store.enqueue_firing(
        reactive_existing.trigger_id,
        event.event_id,
        event,
        expected_rule_uid=reactive_existing.rule_uid,
    )
    assert reactive_store.save_thread_key_binding(reactive_existing.trigger_id, "C1:1700.1", "$thread_root")

    legacy_path = legacy_external_triggers_path(live_paths.control_state_root)
    migrated_path = legacy_path.with_name("triggers.json.migrated")
    legacy_payload = {
        "version": 1,
        "triggers": {
            ed25519_record.trigger_id: ed25519_record.model_dump(mode="json"),
            callback_record.trigger_id: callback_record.model_dump(mode="json"),
            colliding_direct.trigger_id: colliding_direct.model_dump(mode="json"),
        },
    }
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    with capture_logs() as logs:
        imported = migrate_legacy_external_triggers_if_present(live_paths)

    assert imported == 3
    assert not legacy_path.exists()
    assert migrated_path.is_file()
    assert any(
        log.get("old_trigger_id") == "slack_watch_shared" and log.get("new_trigger_id") == "slack_watch_shared_reactive"
        for log in logs
    )

    store = ExternalTriggerStore(live_paths)
    assert store.get_record("deploy_hook") == ed25519_record
    assert store.get_record("cb_once", now=callback_record.created_at) == callback_record
    assert store.get_record("slack_watch_shared") == colliding_direct

    # Reactive rule and all child history (firings + thread keys) moved cleanly under the deterministic new ID.
    assert reactive_store.get_trigger("slack_watch_shared") is None
    rekeyed = reactive_store.get_trigger("slack_watch_shared_reactive")
    assert rekeyed is not None
    assert rekeyed.rule_uid == reactive_existing.rule_uid
    assert [f.dedupe_key for f in reactive_store.list_firings(trigger_id="slack_watch_shared_reactive")] == [
        "T1:C1:1700.1",
    ]
    assert reactive_store.get_thread_key_binding("slack_watch_shared_reactive", "C1:1700.1") == "$thread_root"

    # Deleting an imported record and replaying a lingering triggers.json after restart must remain idempotent.
    store.delete_record("deploy_hook", actor_user_id=_OWNER, config=seed_config)
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    assert migrate_legacy_external_triggers_if_present(live_paths) == 0
    assert not legacy_path.exists()
    assert store.get_record("deploy_hook") is None
    assert store.get_record("cb_once", now=callback_record.created_at) == callback_record


def test_legacy_json_import_rejects_corrupt_file_without_archiving(tmp_path: Path) -> None:
    """Corrupt legacy JSON fails closed, is not archived, and succeeds once repaired."""
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    migrated_path = legacy_path.with_name("triggers.json.migrated")
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text("{not valid json", encoding="utf-8")

    store = ExternalTriggerStore(paths)
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        store.list_records()
    with pytest.raises(TriggerRegistryError, match="invalid"):
        migrate_legacy_external_triggers_if_present(paths)

    assert legacy_path.is_file()
    assert not migrated_path.exists()
    with sqlite3.connect(store.db_path) as conn:
        assert not has_applied_migration(conn, LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME)

    seed_store = ExternalTriggerStore(_runtime_paths(tmp_path / "seed"))
    repaired = _create(seed_store, _config(), trigger_id="repaired")
    legacy_path.write_text(
        json.dumps({"version": 1, "triggers": {repaired.trigger_id: repaired.model_dump(mode="json")}}),
        encoding="utf-8",
    )
    assert store.get_record("repaired") == repaired
    assert not legacy_path.exists()
    assert migrated_path.is_file()


def test_unified_registry_enforces_cross_kind_trigger_id_uniqueness_and_quota_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared SQLite primary key enforces cross-kind uniqueness while keeping per-kind quotas isolated."""
    paths = _runtime_paths(tmp_path)
    config = _config(max_triggers_per_owner=1, callback_ttl_seconds=60)
    direct_store = ExternalTriggerStore(paths)
    reactive_store = ReactiveTriggerStore(paths)

    direct = _create(direct_store, config, trigger_id="shared_direct")
    with pytest.raises(ReactiveTriggerDuplicateError, match="shared_direct"):
        reactive_store.create_trigger(_reactive_record("shared_direct"))

    # Direct quota (1) must not block reactive trigger creation for the same owner.
    reactive = reactive_store.create_trigger(_reactive_record("shared_reactive"), max_per_owner=1)
    assert reactive.trigger_id == "shared_reactive"

    # Reactive trigger ID blocks creating a direct trigger with the same ID.
    with pytest.raises(ExternalTriggerDuplicateError, match="shared_reactive"):
        _create(direct_store, _config(max_triggers_per_owner=5), trigger_id="shared_reactive")

    # Reactive quota (1) blocks another reactive trigger, while direct quota (5) allows another direct trigger.
    with pytest.raises(ReactiveTriggerStoreError, match="limit"):
        reactive_store.create_trigger(_reactive_record("reactive_over_quota"), max_per_owner=1)
    second_direct = _create(direct_store, _config(max_triggers_per_owner=5), trigger_id="second_direct")
    assert second_direct.trigger_id == "second_direct"

    # An expired single-use direct callback frees its trigger_id atomically for reactive creation.
    callback, _token = _create_capability(
        direct_store,
        _config(max_triggers_per_owner=5, callback_ttl_seconds=60),
        trigger_id="ephemeral_cb",
    )
    assert callback.expires_at is not None
    monkeypatch.setattr(reactive_trigger_store, "time", SimpleNamespace(time=lambda: callback.expires_at))
    replacement = reactive_store.create_trigger(_reactive_record("ephemeral_cb"), max_per_owner=5)
    assert replacement.trigger_id == "ephemeral_cb"
    assert direct_store.get_record("ephemeral_cb", now=callback.created_at) is None
    assert direct_store.get_record(direct.trigger_id) == direct


@pytest.mark.asyncio
async def test_corrupt_legacy_json_does_not_block_startup_or_reactive_store(tmp_path: Path) -> None:
    """Blocker #1: corrupt legacy triggers.json logs on startup, keeps reactive rules healthy, and fails direct closed."""
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text("{corrupt json", encoding="utf-8")

    # Startup storage preparation must log and succeed instead of aborting MindRoom.
    with capture_logs() as logs:
        await prepare_runtime_storage(paths)
    assert any(log.get("log_level") == "error" and "triggers.json" in str(log.get("legacy_path", "")) for log in logs)
    assert legacy_path.is_file()
    assert not legacy_path.with_name("triggers.json.migrated").exists()

    # Healthy ReactiveTriggerStore init and full CRUD must work normally despite corrupt direct JSON.
    reactive_store = ReactiveTriggerStore(paths)
    created = reactive_store.create_trigger(_reactive_record("healthy_reactive"))
    assert reactive_store.get_trigger("healthy_reactive") == created
    assert [r.trigger_id for r in reactive_store.list_triggers()] == ["healthy_reactive"]
    assert reactive_store.delete_trigger("healthy_reactive") is True

    # Direct-trigger reads AND writes must fail closed until triggers.json is repaired.
    direct_store = ExternalTriggerStore(paths)
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        direct_store.list_records()
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        direct_store.get_record("any_hook")
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        _create(direct_store, _config(), trigger_id="new_hook")
    assert legacy_path.is_file()


@pytest.mark.parametrize(
    "source",
    [
        GitHubPRSourceSpec(repo="mindroom-ai/mindroom", number=42),
        ScriptCheckSourceSpec(agent="watcher", room_id="!room:example.org", source_digest="a" * 64),
    ],
    ids=["github_pr", "script_check"],
)
def test_legacy_json_collision_with_unrekeyable_reactive_trigger_fails_closed(
    tmp_path: Path,
    source: GitHubPRSourceSpec | ScriptCheckSourceSpec,
) -> None:
    """Blocker #2: colliding github_pr/script_check rules cannot be safely re-keyed, so direct migration fails closed."""
    seed_store = ExternalTriggerStore(_runtime_paths(tmp_path / "seed"))
    seed_config = _config(callback_ttl_seconds=60)
    colliding_direct = _create(seed_store, seed_config, trigger_id="shared_poller")
    other_direct = _create(seed_store, seed_config, trigger_id="other_hook")

    live_paths = _runtime_paths(tmp_path / "live")
    assert live_paths.control_state_root is not None
    reactive_store = ReactiveTriggerStore(live_paths)
    existing_reactive = reactive_store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="shared_poller",
            owner_user_id=_OWNER,
            source=source,
            target=TriggerTargetSpec(room_id="!room:example.org", thread_id="$t", agent="watcher", prompt="watch"),
            created_at=1_764_000_000.0,
            updated_at=1_764_000_000.0,
        ),
    )

    legacy_path = legacy_external_triggers_path(live_paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "version": 1,
                "triggers": {
                    colliding_direct.trigger_id: colliding_direct.model_dump(mode="json"),
                    other_direct.trigger_id: other_direct.model_dump(mode="json"),
                },
            },
        ),
        encoding="utf-8",
    )

    # Strict direct migration and ExternalTriggerStore fail closed without archiving or partial writes.
    with pytest.raises(TriggerRegistryError, match="collides"):
        migrate_legacy_external_triggers_if_present(live_paths)
    direct_store = ExternalTriggerStore(live_paths)
    with pytest.raises(ExternalTriggerStoreError, match="collides"):
        direct_store.list_records()
    assert legacy_path.is_file()
    assert not legacy_path.with_name("triggers.json.migrated").exists()
    assert reactive_store.get_trigger("shared_poller") == existing_reactive

    # Startup best-effort migration does not crash and reactive rules continue working.
    assert migrate_legacy_external_triggers_if_present(live_paths, best_effort=True) == 0
    assert reactive_store.get_trigger("shared_poller") == existing_reactive

    # Expired single-use direct trigger colliding with the same ID IS skipped cleanly and lets migration succeed.
    expired_cb, _token = _create_capability(seed_store, seed_config, trigger_id="expired_colliding")
    expired_cb = expired_cb.model_copy(update={"trigger_id": "shared_poller", "expires_at": 1})
    legacy_path.write_text(
        json.dumps(
            {
                "version": 1,
                "triggers": {
                    expired_cb.trigger_id: expired_cb.model_dump(mode="json"),
                    other_direct.trigger_id: other_direct.model_dump(mode="json"),
                },
            },
        ),
        encoding="utf-8",
    )
    assert migrate_legacy_external_triggers_if_present(live_paths) == 1
    assert not legacy_path.exists()
    assert direct_store.get_record("other_hook") == other_direct
    assert reactive_store.get_trigger("shared_poller") == existing_reactive


def test_targeted_replay_cleanup_preserves_concurrently_rotated_live_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker #3: replay cleanup retires only exact obsolete scopes and never sweeps a concurrently rotated live scope."""
    config = _config(callback_ttl_seconds=60)
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    store = ExternalTriggerStore(paths)
    replay_store = external_trigger_replay_store(paths.control_state_root)

    rec_a = _create(store, config, trigger_id="hook_a")
    rec_b = _create(store, config, trigger_id="hook_b")
    scope_a1 = f"{rec_a.uid}:1"
    scope_b1 = f"{rec_b.uid}:1"
    assert replay_store.claim_nonce(scope_a1, "nonce-a1", now=1_000, ttl_seconds=300)
    assert replay_store.claim_nonce(scope_b1, "nonce-b1", now=1_000, ttl_seconds=300)

    # Simulate a concurrent key rotation + live delivery on hook_b AFTER hook_a's delete commits
    # but BEFORE hook_a's post-commit replay cleanup runs.
    new_key = base64.b64encode(b"B" * 32).decode("ascii")
    original_delete_scopes = replay_store.delete_scopes
    rotated_live_scope: list[str] = []

    concurrent_store = ExternalTriggerStore(paths)

    def delete_scopes_with_concurrent_rotation(scopes: Iterable[str]) -> None:
        rotated = concurrent_store.rotate_key(
            "hook_b",
            public_key=new_key,
            key_id="v2",
            actor_user_id=_OWNER,
            config=config,
        )
        live_scope = f"{rotated.uid}:{rotated.auth_epoch}"
        rotated_live_scope.append(live_scope)
        assert replay_store.claim_nonce(live_scope, "nonce-b2", now=1_000, ttl_seconds=300)
        original_delete_scopes(scopes)

    monkeypatch.setattr(store._replay_store, "delete_scopes", delete_scopes_with_concurrent_rotation)
    store.delete_record("hook_a", actor_user_id=_OWNER, config=config)

    # Obsolete scopes (deleted hook_a:1 and rotated-away hook_b:1) were retired,
    # while the concurrently created live scope hook_b:2 MUST survive intact!
    assert rotated_live_scope == [f"{rec_b.uid}:2"]
    assert replay_store.claim_nonce(scope_a1, "nonce-a1", now=1_000, ttl_seconds=300) is True
    assert replay_store.claim_nonce(scope_b1, "nonce-b1", now=1_000, ttl_seconds=300) is True
    assert replay_store.claim_nonce(f"{rec_b.uid}:2", "nonce-b2", now=1_000, ttl_seconds=300) is False


def _create_permissive_pre_v7_wal_db(db_path: Path) -> tuple[Path, Path]:
    """Create a 0644 pre-v7 WAL SQLite DB with 0644 -wal/-shm sidecars."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    shm_path = db_path.with_name(f"{db_path.name}-shm")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        conn.executescript(
            """
            CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
            INSERT INTO schema_version (version) VALUES (6);
            CREATE TABLE reactive_triggers (
                trigger_id TEXT PRIMARY KEY, rule_uid TEXT NOT NULL, owner_user_id TEXT NOT NULL,
                source_type TEXT NOT NULL, source_room_id TEXT, source_id TEXT,
                enabled INTEGER NOT NULL DEFAULT 1, disabled_reason TEXT, once INTEGER NOT NULL DEFAULT 0,
                expires_at REAL, max_fires_per_hour INTEGER NOT NULL, cooldown_seconds INTEGER NOT NULL DEFAULT 0,
                fire_count INTEGER NOT NULL DEFAULT 0, last_fired_at REAL, spec_json TEXT NOT NULL,
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE applied_migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL);
            """,
        )
        conn.commit()
    for path in (db_path, wal_path, shm_path):
        assert path.exists()
        path.chmod(0o644)
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    return wal_path, shm_path


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes are not enforced on Windows")
def test_fresh_trigger_registry_db_is_created_0600_and_reopen_is_write_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh DBs are pre-created 0600 before sqlite3 opens them, and reopening a 0600 DB calls no chmod or write."""
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    db_path = paths.control_state_root / "reactive_triggers.db"
    modes_at_sqlite_open: list[int] = []
    real_sqlite_connect = trigger_registry.sqlite3.connect

    def _tracking_connect(
        target: str | Path,
        *,
        timeout: float = 5.0,
        isolation_level: str | None = "",
    ) -> sqlite3.Connection:
        if target == db_path:
            assert db_path.exists()
            modes_at_sqlite_open.append(stat.S_IMODE(db_path.stat().st_mode))
        return real_sqlite_connect(target, timeout=timeout, isolation_level=isolation_level)

    previous_umask = os.umask(0o022)
    try:
        with monkeypatch.context() as ctx:
            ctx.setattr(trigger_registry.sqlite3, "connect", _tracking_connect)
            created = _create(ExternalTriggerStore(paths), _config(), trigger_id="fresh_hook")
    finally:
        os.umask(previous_umask)

    assert modes_at_sqlite_open
    assert all(mode == 0o600 for mode in modes_at_sqlite_open)
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    bytes_before_reopen = db_path.read_bytes()
    chmod_calls: list[Path] = []
    real_path_chmod = type(db_path).chmod

    def _track_chmod(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        chmod_calls.append(self)
        real_path_chmod(self, mode, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as ctx:
        ctx.setattr(type(db_path), "chmod", _track_chmod)
        ReactiveTriggerStore(paths)
        assert ExternalTriggerStore(paths).get_record("fresh_hook") == created

    assert chmod_calls == []
    assert db_path.read_bytes() == bytes_before_reopen


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes are not enforced on Windows")
def test_upgrading_0644_pre_v7_wal_db_tightens_permissions_before_direct_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upgrading a 0644 pre-v7 WAL DB tightens the DB and -wal/-shm sidecars to 0600 before direct JSON import."""
    seed_record = _create(ExternalTriggerStore(_runtime_paths(tmp_path / "seed")), _config(), trigger_id="migrated")
    paths = _runtime_paths(tmp_path / "upgrade")
    assert paths.control_state_root is not None
    db_path = paths.control_state_root / "reactive_triggers.db"
    wal_path, shm_path = _create_permissive_pre_v7_wal_db(db_path)

    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({"version": 1, "triggers": {seed_record.trigger_id: seed_record.model_dump(mode="json")}}),
        encoding="utf-8",
    )

    modes_before_open: list[tuple[int, int | None, int | None]] = []
    modes_before_insert: list[int] = []
    real_sqlite_connect = trigger_registry.sqlite3.connect
    real_insert_direct = trigger_registry.insert_direct_trigger_row

    def _tracking_connect(
        target: str | Path,
        *,
        timeout: float = 5.0,
        isolation_level: str | None = "",
    ) -> sqlite3.Connection:
        if target == db_path:
            modes_before_open.append(
                (
                    stat.S_IMODE(db_path.stat().st_mode),
                    stat.S_IMODE(wal_path.stat().st_mode) if wal_path.exists() else None,
                    stat.S_IMODE(shm_path.stat().st_mode) if shm_path.exists() else None,
                ),
            )
        return real_sqlite_connect(target, timeout=timeout, isolation_level=isolation_level)

    def _tracking_insert_direct(conn: sqlite3.Connection, record: ExternalTriggerRecord) -> None:
        modes_before_insert.append(stat.S_IMODE(db_path.stat().st_mode))
        real_insert_direct(conn, record)

    with monkeypatch.context() as ctx:
        ctx.setattr(trigger_registry.sqlite3, "connect", _tracking_connect)
        ctx.setattr(trigger_registry, "insert_direct_trigger_row", _tracking_insert_direct)
        assert ExternalTriggerStore(paths).get_record("migrated") == seed_record

    assert modes_before_open[0] == (0o600, 0o600, 0o600)
    assert modes_before_insert == [0o600]
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    assert not wal_path.exists()
    assert not shm_path.exists()


def _queued_retired_scopes(db_path: Path) -> set[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[0] for row in conn.execute("SELECT replay_scope FROM retired_replay_scopes").fetchall()}


def test_retired_replay_scopes_survive_unlink_failure_and_restart_until_acked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retired scopes persist before commit, survive unlink/ack failures and restarts, and clean up idempotently."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    store = ExternalTriggerStore(runtime_paths)
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)

    rec_a = _create(store, config, trigger_id="hook_a")
    rec_b = _create(store, config, trigger_id="hook_b")
    rec_c = _create(store, config, trigger_id="hook_c")
    scope_a1, scope_b1, scope_c1 = f"{rec_a.uid}:1", f"{rec_b.uid}:1", f"{rec_c.uid}:1"
    for scope, nonce in ((scope_a1, "n-a1"), (scope_b1, "n-b1"), (scope_c1, "n-c1")):
        assert replay_store.claim_nonce(scope, nonce, now=1_000, ttl_seconds=300)

    replay_dir = runtime_paths.control_state_root / "external_triggers" / "replay"
    original_unlink = type(replay_dir).unlink

    def _failing_unlink(path: Path, *args: object, **kwargs: object) -> None:
        if path.parent == replay_dir:
            msg = "permission denied"
            raise OSError(msg)
        original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(type(replay_dir), "unlink", _failing_unlink)
        with pytest.raises(ExternalTriggerStoreError, match="unavailable"):
            store.delete_record("hook_a", actor_user_id=_OWNER, config=config)
        assert store.get_record("hook_a") is None
        assert _queued_retired_scopes(store.db_path) == {scope_a1}

        new_key = base64.b64encode(b"C" * 32).decode("ascii")
        with pytest.raises(ExternalTriggerStoreError, match="unavailable"):
            store.rotate_key("hook_b", public_key=new_key, key_id="v2", actor_user_id=_OWNER, config=config)
        assert _queued_retired_scopes(store.db_path) == {scope_a1, scope_b1}

    # Retired replay files survived the failed unlinks; new rotated epoch is live.
    scope_b2 = f"{rec_b.uid}:2"
    assert replay_store.claim_nonce(scope_a1, "n-a1", now=1_000, ttl_seconds=300) is False
    assert replay_store.claim_nonce(scope_b1, "n-b1", now=1_000, ttl_seconds=300) is False
    assert replay_store.claim_nonce(scope_b2, "n-b2", now=1_000, ttl_seconds=300) is True

    # Simulate a restart and an ack failure after delete_scopes already removed the files.
    restarted = ExternalTriggerStore(runtime_paths)

    def _failing_ack(_conn: sqlite3.Connection, _scopes: Iterable[str]) -> None:
        msg = "transient lock"
        raise sqlite3.OperationalError(msg)

    with monkeypatch.context() as ctx:
        ctx.setattr(trigger_registry, "ack_retired_replay_scopes", _failing_ack)
        with pytest.raises(ExternalTriggerStoreError, match="unavailable"):
            restarted.set_enabled("hook_c", enabled=False, actor_user_id=_OWNER, config=config)

    assert _queued_retired_scopes(store.db_path) == {scope_a1, scope_b1}
    for scope in (scope_a1, scope_b1):
        assert not list(replay_dir.glob(f"{hashlib.sha256(scope.encode()).hexdigest()}*"))

    # Next drain retries delete_scopes idempotently (files already gone) and acks queued rows cleanly.
    restarted.set_enabled("hook_c", enabled=True, actor_user_id=_OWNER, config=config)
    assert _queued_retired_scopes(store.db_path) == set()
    assert replay_store.claim_nonce(scope_a1, "n-a1", now=1_000, ttl_seconds=300) is True
    assert replay_store.claim_nonce(scope_b1, "n-b1", now=1_000, ttl_seconds=300) is True
    assert replay_store.claim_nonce(scope_b2, "n-b2", now=1_000, ttl_seconds=300) is False
    assert replay_store.claim_nonce(scope_c1, "n-c1", now=1_000, ttl_seconds=300) is False


def test_rotating_webhook_before_first_delivery_retires_scope_from_legacy_replay_json(tmp_path: Path) -> None:
    """Rotating a webhook before legacy replay.json is split retires its old scope so later deliveries never restore it."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    store = ExternalTriggerStore(runtime_paths)

    rec_a = _create(store, config, trigger_id="hook_a")
    rec_b = _create(store, config, trigger_id="hook_b")
    scope_a1 = f"{rec_a.uid}:1"
    scope_b1 = f"{rec_b.uid}:1"

    legacy_replay = runtime_paths.control_state_root / "external_triggers" / "replay.json"
    legacy_replay.parent.mkdir(parents=True, exist_ok=True)
    legacy_replay.write_text(
        json.dumps(
            {
                "nonces": {
                    scope_a1: {"nonce-a1": {"expires_at": 2_000}},
                    scope_b1: {"nonce-b1": {"expires_at": 2_000}},
                },
                "events": {
                    scope_a1: {"event-a1": {"state": "delivered", "expires_at": 2_000}},
                    scope_b1: {"event-b1": {"state": "delivered", "expires_at": 2_000}},
                },
                "threads": {},
            },
        ),
        encoding="utf-8",
    )
    replay_dir = runtime_paths.control_state_root / "external_triggers" / "replay"
    assert not replay_dir.exists()

    # Rotate hook_a BEFORE any delivery accesses legacy replay.json.
    new_key = base64.b64encode(b"D" * 32).decode("ascii")
    rotated = store.rotate_key("hook_a", public_key=new_key, key_id="v2", actor_user_id=_OWNER, config=config)
    scope_a2 = f"{rotated.uid}:2"

    assert not legacy_replay.exists()
    assert _queued_retired_scopes(store.db_path) == set()
    retired_stem = hashlib.sha256(scope_a1.encode()).hexdigest()
    assert not list(replay_dir.glob(f"{retired_stem}*"))

    # Next deliveries preserve hook_b's legacy claims and never recreate the retired hook_a epoch-1 scope.
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)
    assert replay_store.claim_nonce(scope_b1, "nonce-b1", now=1_000, ttl_seconds=300) is False
    assert replay_store.claim_event_id(scope_b1, "event-b1", now=1_000, ttl_seconds=300) is DeliveryEventClaim.DELIVERED
    assert replay_store.claim_nonce(scope_a2, "nonce-a2", now=1_000, ttl_seconds=300) is True
    assert not list(replay_dir.glob(f"{retired_stem}*"))


@pytest.mark.asyncio
async def test_unreadable_legacy_triggers_json_allows_startup_and_reactive_but_fails_direct_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PermissionError on legacy triggers.json lets startup and reactive rules run while failing direct ops closed."""
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    real_stat = type(legacy_path).stat
    real_read_text = type(legacy_path).read_text

    def _permission_denied_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == legacy_path:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    def _permission_denied_read_text(
        self: Path,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> str:
        if self == legacy_path:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_read_text(self, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(type(legacy_path), "stat", _permission_denied_stat)
    monkeypatch.setattr(type(legacy_path), "read_text", _permission_denied_read_text)

    # Startup storage preparation (best_effort=True) logs and succeeds.
    with capture_logs() as logs:
        await prepare_runtime_storage(paths)
    assert any(log.get("log_level") == "error" and "triggers.json" in str(log.get("legacy_path", "")) for log in logs)

    # ReactiveTriggerStore works normally despite unreadable legacy direct JSON.
    reactive_store = ReactiveTriggerStore(paths)
    created = reactive_store.create_trigger(_reactive_record("healthy_reactive"))
    assert reactive_store.get_trigger("healthy_reactive") == created

    # Strict migration and direct-trigger reads/writes fail closed instead of treating triggers.json as absent.
    with pytest.raises(TriggerRegistryError, match="invalid"):
        migrate_legacy_external_triggers_if_present(paths)
    direct_store = ExternalTriggerStore(paths)
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        direct_store.list_records()
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        direct_store.get_record("legacy_hook")
    with pytest.raises(ExternalTriggerStoreError, match="invalid"):
        _create(direct_store, _config(), trigger_id="legacy_hook")

    # Read-only active listing fails closed by default and reports via on_legacy_error when provided.
    with pytest.raises(ReactiveTriggerStoreError, match="invalid"):
        list_active_triggers_readonly(paths, now_ms=1_764_000_000_000)
    legacy_errors: list[Exception] = []
    reactive_active, direct_active = list_active_triggers_readonly(
        paths,
        now_ms=1_764_000_000_000,
        on_legacy_error=legacy_errors.append,
    )
    assert [r.trigger_id for r in reactive_active] == ["healthy_reactive"]
    assert direct_active == []
    assert len(legacy_errors) == 1


def test_cold_upgrade_reconciles_orphaned_replay_files_for_empty_legacy_triggers_json(tmp_path: Path) -> None:
    """Cold upgrade with an empty triggers.json still removes orphaned pre-upgrade consumed single-use replay files."""
    paths = _runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps({"version": 1, "triggers": {}}), encoding="utf-8")

    replay_store = external_trigger_replay_store(paths.control_state_root)
    orphaned_scope = "consumed-before-upgrade:1"
    legacy_orphaned_scope = "consumed-in-legacy-replay:1"
    assert replay_store.claim_event_id(orphaned_scope, "ev-1", now=1_000, ttl_seconds=300) is DeliveryEventClaim.FRESH
    replay_store.mark_event_delivered(orphaned_scope, "ev-1", now=1_000, ttl_seconds=300)
    legacy_replay = paths.control_state_root / "external_triggers" / "replay.json"
    legacy_replay.write_text(
        json.dumps(
            {
                "nonces": {},
                "events": {legacy_orphaned_scope: {"ev-2": {"state": "delivered", "expires_at": 2_000}}},
                "threads": {},
            },
        ),
        encoding="utf-8",
    )
    replay_dir = paths.control_state_root / "external_triggers" / "replay"
    orphan_stem = hashlib.sha256(orphaned_scope.encode()).hexdigest()
    legacy_orphan_stem = hashlib.sha256(legacy_orphaned_scope.encode()).hexdigest()
    assert list(replay_dir.glob(f"{orphan_stem}*"))

    assert migrate_legacy_external_triggers_if_present(paths) == 0
    assert not legacy_path.exists()
    assert legacy_path.with_name("triggers.json.migrated").is_file()
    assert not legacy_replay.exists()
    assert not list(replay_dir.glob(f"{orphan_stem}*"))
    assert not list(replay_dir.glob(f"{legacy_orphan_stem}*"))


def test_cold_upgrade_reconciles_orphaned_split_and_legacy_replay_without_touching_concurrent_new_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold upgrade prunes pre-upgrade dead scopes from replay/ and replay.json while preserving live and post-migration scopes."""
    config = _config()
    seed_store = ExternalTriggerStore(_runtime_paths(tmp_path / "seed"))
    live_record = _create(seed_store, config, trigger_id="live_hook")
    live_scope = f"{live_record.uid}:1"
    orphan_split_scope = "orphan-split-cb:1"
    orphan_legacy_scope = "orphan-legacy-cb:1"

    paths = _runtime_paths(tmp_path / "live")
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({"version": 1, "triggers": {live_record.trigger_id: live_record.model_dump(mode="json")}}),
        encoding="utf-8",
    )

    # Seed both an orphaned split file in replay/ and a legacy replay.json holding live + orphaned scopes.
    replay_store = external_trigger_replay_store(paths.control_state_root)
    assert replay_store.claim_nonce(orphan_split_scope, "n-split", now=1_000, ttl_seconds=300)
    legacy_replay = paths.control_state_root / "external_triggers" / "replay.json"
    legacy_replay.write_text(
        json.dumps(
            {
                "nonces": {
                    live_scope: {"n-live": {"expires_at": 2_000}},
                    orphan_legacy_scope: {"n-old": {"expires_at": 2_000}},
                },
                "events": {},
                "threads": {},
            },
        ),
        encoding="utf-8",
    )

    # Simulate a concurrent post-migration trigger creation + delivery between commit and prune.
    concurrent_live_scopes: list[str] = []
    real_prune = trigger_registry.DeliveryReplayStore.prune_unreferenced_scopes

    def _prune_after_concurrent_create(
        self: trigger_registry.DeliveryReplayStore,
        live_scopes: Iterable[str],
        *,
        candidate_stems: Iterable[str],
    ) -> None:
        concurrent_record = _create(ExternalTriggerStore(paths), config, trigger_id="concurrent_new_hook")
        new_scope = f"{concurrent_record.uid}:1"
        concurrent_live_scopes.append(new_scope)
        assert replay_store.claim_nonce(new_scope, "n-new", now=1_000, ttl_seconds=300)
        real_prune(self, frozenset(live_scopes), candidate_stems=frozenset(candidate_stems))

    monkeypatch.setattr(
        trigger_registry.DeliveryReplayStore,
        "prune_unreferenced_scopes",
        _prune_after_concurrent_create,
    )

    assert migrate_legacy_external_triggers_if_present(paths) == 1
    assert not legacy_replay.exists()
    replay_dir = paths.control_state_root / "external_triggers" / "replay"
    for orphan in (orphan_split_scope, orphan_legacy_scope):
        assert not list(replay_dir.glob(f"{hashlib.sha256(orphan.encode()).hexdigest()}*"))

    # Both the imported live scope and the concurrently created post-migration scope survived intact.
    assert len(concurrent_live_scopes) == 1
    assert replay_store.claim_nonce(live_scope, "n-live", now=1_000, ttl_seconds=300) is False
    assert replay_store.claim_nonce(concurrent_live_scopes[0], "n-new", now=1_000, ttl_seconds=300) is False


def test_corrupt_legacy_replay_json_does_not_block_triggers_json_import_or_disable(tmp_path: Path) -> None:
    """Corrupt replay.json must not block triggers.json migration or listing/disabling webhooks, while delivery fails closed."""
    config = _config()
    seed_record = _create(ExternalTriggerStore(_runtime_paths(tmp_path / "seed")), config, trigger_id="live_hook")

    paths = _runtime_paths(tmp_path / "live")
    assert paths.control_state_root is not None
    legacy_path = legacy_external_triggers_path(paths.control_state_root)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({"version": 1, "triggers": {seed_record.trigger_id: seed_record.model_dump(mode="json")}}),
        encoding="utf-8",
    )
    legacy_replay = paths.control_state_root / "external_triggers" / "replay.json"
    legacy_replay.write_text("{corrupt replay json", encoding="utf-8")

    store = ExternalTriggerStore(paths)
    with capture_logs() as logs:
        records = store.list_records()
    assert [r.trigger_id for r in records] == ["live_hook"]
    assert not legacy_path.exists()
    assert legacy_path.with_name("triggers.json.migrated").is_file()
    assert any(log.get("log_level") == "warning" and "triggers.json" in str(log.get("legacy_path", "")) for log in logs)

    # Owners can still inspect and disable imported webhooks even while replay.json is corrupt.
    disabled = store.set_enabled("live_hook", enabled=False, actor_user_id=_OWNER, config=config)
    assert disabled.enabled is False

    # Delivery replay itself continues to fail closed on corrupt replay.json.
    replay_store = external_trigger_replay_store(paths.control_state_root)
    with pytest.raises(DeliveryReplayStoreError, match="invalid delivery replay store JSON"):
        replay_store.claim_nonce(f"{seed_record.uid}:1", "nonce-1", now=1_000, ttl_seconds=300)
