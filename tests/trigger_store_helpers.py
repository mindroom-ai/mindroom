"""Shared fixtures for trigger records and delivery."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import nio

from mindroom.external_triggers.store import (
    ExternalTriggerRecord,
    ExternalTriggerStore,
    ExternalTriggerTarget,
    public_key_fingerprint,
)
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriggerTargetSpec,
)
from mindroom.thread_tags import RESOLVED_THREAD_TAG, THREAD_TAGS_EVENT_TYPE, _thread_tag_state_key
from tests.access_schema_support import joined_member_state_response

if TYPE_CHECKING:
    from unittest.mock import AsyncMock

    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.models import DisabledReason

_PUBLIC_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


def refuse_resolved_tag_write(
    client: AsyncMock,
    room_id: str,
    thread_id: str,
    *,
    requester: str,
) -> None:
    """Report a resolved thread and permission to write it, then refuse the actual Matrix PUT."""
    key = _thread_tag_state_key(thread_id, RESOLVED_THREAD_TAG)
    record = {"set_by": requester, "set_at": "2026-11-22T12:00:00+00:00"}
    users = {client.user_id: 50, requester: 50}
    powers = {"state_default": 50, "users": users}
    states = {(THREAD_TAGS_EVENT_TYPE, key): record, ("m.room.power_levels", ""): powers}

    def read_state(
        room_id: str,
        event_type: str,
        state_key: str = "",
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        if event_type == "m.room.member":
            return joined_member_state_response(room_id, event_type, state_key, joined_users=users)
        return nio.RoomGetStateEventResponse(states[event_type, state_key], event_type, state_key, room_id)

    client.room_get_state_event.side_effect = read_state
    client.joined_members.return_value = nio.JoinedMembersResponse.from_dict(
        {"joined": {user: {"display_name": user} for user in users}},
        room_id,
    )
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [{"type": THREAD_TAGS_EVENT_TYPE, "state_key": key, "content": record}],
        room_id,
    )
    client.room_put_state.return_value = nio.RoomPutStateError("Refused by homeserver", status_code="M_FORBIDDEN")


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
    """Write an exact snapshot, including disabled or expired records a create call would not produce."""
    path = ExternalTriggerStore(runtime_paths).store_path
    path.parent.mkdir(parents=True, exist_ok=True)
    triggers = {record.trigger_id: record.model_dump(mode="json") for record in records}
    path.write_text(json.dumps({"version": 1, "triggers": triggers}), encoding="utf-8")
