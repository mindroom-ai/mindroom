"""Matrix dispatch executor for accepted external triggers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from mindroom.constants import (
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SILENT_SCHEDULE_EVENT_TYPE,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TRIGGER_HEALTH_KEY,
    TRIGGER_HEALTH_SOURCE_KIND,
)
from mindroom.dispatch_source import EXTERNAL_TRIGGER_SOURCE_KIND
from mindroom.external_triggers.models import HEARTBEAT_TRIGGER_KIND
from mindroom.hooks.sender import send_matrix_message
from mindroom.logging_config import get_logger
from mindroom.matrix.mentions import format_entity_mention
from mindroom.matrix.message_builder import build_message_content, markdown_to_html, silent_wake_extra_content
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.thread_tags import reopen_thread_if_resolved

if TYPE_CHECKING:
    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.external_triggers.models import ExternalTriggerPayload
    from mindroom.external_triggers.store import TriggerDeliverySnapshot
    from mindroom.matrix.conversation_reads import ConversationReader

__all__ = ["execute_external_trigger", "is_external_trigger_owner_joined_target_room", "post_external_trigger_notice"]

logger = get_logger(__name__)

_EXTERNAL_TRIGGER_ID_KEY = "io.mindroom.external_trigger.id"
_EXTERNAL_TRIGGER_KIND_KEY = "io.mindroom.external_trigger.kind"
_EXTERNAL_TRIGGER_EVENT_ID_KEY = "io.mindroom.external_trigger.event_id"


def _build_external_trigger_text(target_text: str, payload: ExternalTriggerPayload) -> str:
    """Build visible trigger text from a target mention and unmodified request payload."""
    if payload.title:
        sections = [
            f"{target_text} {payload.title}",
            payload.message,
        ]
    else:
        sections = [f"{target_text} {payload.message}"]

    if payload.data:
        data_json = json.dumps(payload.data, indent=2, sort_keys=True)
        sections.append(f"```json\n{data_json}\n```")

    return "\n\n".join(sections)


async def execute_external_trigger(
    *,
    client: nio.AsyncClient,
    snapshot: TriggerDeliverySnapshot,
    payload: ExternalTriggerPayload,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader,
    continue_thread_event_id: str | None = None,
) -> str | None:
    """Post one authenticated external trigger payload to its configured Matrix target.

    ``continue_thread_event_id`` names the Matrix thread root an earlier delivery
    with the same ``thread_key`` created; the new message joins that thread
    instead of opening another per-fire root.
    """
    room_id = snapshot.resolved_room_id
    if continue_thread_event_id is not None:
        thread_event_id: str | None = continue_thread_event_id
    else:
        thread_event_id = None if snapshot.target.new_thread else snapshot.target.thread_id
    latest_thread_event_id = None
    if thread_event_id is not None and not snapshot.target.silent:
        latest_thread_event_id = await conversation_reader.latest_thread_event_id(
            room_id=room_id,
            thread_id=thread_event_id,
        )

    plain_target, mentioned_user_ids, markdown_target = format_entity_mention(
        snapshot.target.agent,
        config,
        runtime_paths,
    )
    plain_text = _build_external_trigger_text(plain_target, payload)
    markdown_text = _build_external_trigger_text(markdown_target, payload)
    extra_content = _external_trigger_content_metadata(
        snapshot,
        payload,
        per_fire_root=not snapshot.target.silent and snapshot.target.new_thread and continue_thread_event_id is None,
    )
    if snapshot.target.silent:
        extra_content.update(
            silent_wake_extra_content(
                snapshot.trigger_id,
                snapshot.description.strip() or payload.title or payload.kind,
                thread_event_id,
            ),
        )
    content = build_message_content(
        body=plain_text,
        formatted_body=markdown_to_html(markdown_text),
        mentioned_user_ids=mentioned_user_ids,
        thread_event_id=None if snapshot.target.silent else thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content=extra_content,
    )
    if not snapshot.target.silent and snapshot.target.reopen_on_fire and thread_event_id is not None:
        try:
            await reopen_thread_if_resolved(
                client,
                room_id,
                thread_event_id,
                requester_user_id=snapshot.owner_user_id,
            )
        except Exception:
            logger.warning(
                "Failed to auto-reopen resolved thread before external trigger delivery",
                trigger_id=snapshot.trigger_id,
                room_id=room_id,
                thread_id=thread_event_id,
                exc_info=True,
            )

    delivered = await send_matrix_message(
        client,
        room_id,
        content,
        provenance=SYSTEM_OUTPUT,
        message_type=SILENT_SCHEDULE_EVENT_TYPE if snapshot.target.silent else "m.room.message",
    )
    if delivered is None:
        return None
    return delivered.event_id


async def post_external_trigger_notice(
    *,
    client: nio.AsyncClient,
    snapshot: TriggerDeliverySnapshot,
    text: str,
    status: Literal["failed", "recovered"],
    conversation_reader: ConversationReader,
    error_code: str | None = None,
    detail: str | None = None,
    transaction_id: str | None = None,
) -> str | None:
    """Post a heartbeat status notice without dispatching a turn or mentioning an agent."""
    room_id = snapshot.resolved_room_id
    thread_event_id = None if snapshot.target.new_thread else snapshot.target.thread_id
    latest_thread_event_id = (
        await conversation_reader.latest_thread_event_id(room_id=room_id, thread_id=thread_event_id)
        if thread_event_id is not None
        else None
    )
    health = {"status": status, "trigger_id": snapshot.trigger_id}
    if error_code:
        health["error_code"] = error_code
    if detail:
        health["detail"] = detail
    content = build_message_content(
        body=text,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content={
            "msgtype": "m.notice",
            SKIP_MENTIONS_KEY: True,
            "m.mentions": {},
            _EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
            _EXTERNAL_TRIGGER_KIND_KEY: HEARTBEAT_TRIGGER_KIND,
            SOURCE_KIND_KEY: TRIGGER_HEALTH_SOURCE_KIND,
            TRIGGER_HEALTH_KEY: health,
        },
    )
    # Reopening would emit a tag transition that can wake an agent through a reactive trigger.
    delivered = await send_matrix_message(
        client,
        room_id,
        content,
        provenance=SYSTEM_OUTPUT,
        transaction_id=transaction_id,
    )
    return delivered.event_id if delivered is not None else None


async def is_external_trigger_owner_joined_target_room(
    client: nio.AsyncClient,
    snapshot: TriggerDeliverySnapshot,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool | None:
    """Return whether the trigger owner is currently joined to the delivery room.

    Return None when authoritative state is unreadable so callers can retry safely.
    """
    room_state = await read_room_state(client, snapshot.resolved_room_id)
    if room_state is None:
        return None
    return any(
        room_state.events.get(("m.room.member", user_id), {}).get("membership") == "join"
        for user_id in equivalent_requester_ids(snapshot.owner_user_id, config, runtime_paths)
    )


def _external_trigger_content_metadata(
    snapshot: TriggerDeliverySnapshot,
    payload: ExternalTriggerPayload,
    *,
    per_fire_root: bool,
) -> dict[str, Any]:
    """Return Matrix content metadata for one external trigger dispatch."""
    metadata: dict[str, Any] = {
        SOURCE_KIND_KEY: EXTERNAL_TRIGGER_SOURCE_KIND,
        ORIGINAL_SENDER_KEY: snapshot.owner_user_id,
        _EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
        _EXTERNAL_TRIGGER_KIND_KEY: payload.kind,
        _EXTERNAL_TRIGGER_EVENT_ID_KEY: payload.event_id,
    }
    if per_fire_root:
        metadata[PER_FIRE_THREAD_ROOT_KEY] = True
    return metadata
