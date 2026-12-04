"""Seed persisted trigger records for workflow reads."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING

from mindroom.external_triggers.store import (
    ExternalTriggerRecord,
    ExternalTriggerTarget,
    public_key_fingerprint,
)
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriggerTargetSpec,
)
from mindroom.sqlite_utils import begun
from mindroom.trigger_registry import (
    connect_trigger_registry,
    ensure_trigger_registry_database,
    insert_direct_trigger_row,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.models import DisabledReason

_PUBLIC_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


def reactive_room_trigger(
    trigger_id: str,
    room_id: str,
    thread_id: str | None,
    *,
    watch_thread: str | None = None,
    new_thread: bool = False,
    enabled: bool = True,
    disabled_reason: DisabledReason | None = None,
    expires_at: float | None = None,
) -> ReactiveTriggerRecord:
    """Build a rule watching a room or thread and delivering to its chosen destination."""
    target = TriggerTargetSpec(
        room_id=room_id,
        thread_id=thread_id,
        agent="general",
        new_thread=new_thread,
        prompt="Go",
    )
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        owner_user_id="@user:server",
        source=RoomMessageSourceSpec(room_id=room_id, thread_id=watch_thread),
        target=target,
        enabled=enabled,
        disabled_reason=disabled_reason,
        expires_at=expires_at,
        created_at=1.0,
        updated_at=1.0,
    )


def registered_room_trigger(
    trigger_id: str,
    source_id: str,
    room_id: str,
    thread_id: str,
    *,
    owner_user_id: str,
    private_room_only: bool = False,
) -> ReactiveTriggerRecord:
    """Build a fixed-thread rule for a registered event source."""
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        owner_user_id=owner_user_id,
        source=ExternalEventSourceSpec(
            source_id=source_id,
            source_origin="registered",
            kind="message",
            private_room_only=private_room_only,
        ),
        target=TriggerTargetSpec(room_id=room_id, thread_id=thread_id, agent="general", prompt="Go"),
        created_at=1.0,
        updated_at=1.0,
    )


def external_room_trigger(
    trigger_id: str,
    room_id: str,
    thread_id: str | None,
    *,
    enabled: bool = True,
    expires_at: int | None = None,
) -> ExternalTriggerRecord:
    """Build a reusable trigger record for a room or a specific thread."""
    return ExternalTriggerRecord(
        trigger_id=trigger_id,
        uid=trigger_id,
        version=1,
        auth_epoch=1,
        enabled=enabled,
        owner_user_id="@user:server",
        created_by_agent_name="general",
        created_in_room_id="!creation:server",
        created_in_thread_id="$creation",
        target=ExternalTriggerTarget(room_id=room_id, agent="general", thread_id=thread_id),
        key_id="default",
        public_key=_PUBLIC_KEY,
        public_key_fingerprint=public_key_fingerprint(_PUBLIC_KEY),
        replay_window_seconds=30,
        max_body_bytes=1024,
        created_at=1,
        updated_at=1,
        expires_at=expires_at,
    )


def save_external_triggers(runtime_paths: RuntimePaths, *records: ExternalTriggerRecord) -> None:
    """Seed exact direct trigger records, including disabled or expired records a create call would not produce."""
    assert runtime_paths.control_state_root is not None
    db_path = ensure_trigger_registry_database(runtime_paths.control_state_root)
    with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
        conn.execute("DELETE FROM triggers WHERE kind = 'direct'")
        for record in records:
            insert_direct_trigger_row(conn, record)
