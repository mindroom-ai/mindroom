"""Matrix dispatch executor for accepted external triggers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.agent_activity.recorder import ActivityContext, record_activity
from mindroom.constants import ORIGINAL_SENDER_KEY, PER_FIRE_THREAD_ROOT_KEY, SKIP_MENTIONS_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import EXTERNAL_TRIGGER_SOURCE_KIND
from mindroom.external_triggers.models import HEARTBEAT_TRIGGER_KIND
from mindroom.hooks.sender import send_matrix_message
from mindroom.logging_config import get_logger
from mindroom.matrix import message_builder
from mindroom.matrix.mentions import format_entity_mention
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT, TurnSource
from mindroom.matrix_content_keys import EXTERNAL_TRIGGER_ID_KEY, TRIGGER_HEALTH_KEY, TRIGGER_HEALTH_SOURCE_KIND
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.thread_tags import ThreadTagsPermissionError, reopen_thread_if_resolved
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions

if TYPE_CHECKING:
    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.external_triggers.models import ExternalTriggerPayload
    from mindroom.external_triggers.store import TriggerDeliverySnapshot
    from mindroom.matrix.conversation_reads import ConversationReader

__all__ = [
    "ExternalTriggerReopenPermissionError",
    "execute_external_trigger",
    "is_external_trigger_owner_joined_target_room",
    "post_external_trigger_notice",
]

logger = get_logger(__name__)

_EXTERNAL_TRIGGER_KIND_KEY = "io.mindroom.external_trigger.kind"
_EXTERNAL_TRIGGER_EVENT_ID_KEY = "io.mindroom.external_trigger.event_id"


class ExternalTriggerReopenPermissionError(RuntimeError):
    """A draft-only delivery cannot proceed because Matrix denied the thread reopen."""


def _build_external_trigger_text(target_text: str, payload: ExternalTriggerPayload, *, draft_only: bool = False) -> str:
    """Build visible trigger text from the target, delivery mode and unmodified request payload."""
    if draft_only:
        sections = [f"{target_text} {message_builder.DRAFT_ONLY_WAKE_INSTRUCTION}"]
        if payload.title:
            sections.append(payload.title)
        sections.append(payload.message)
    elif payload.title:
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
    thread_event_id = continue_thread_event_id
    if thread_event_id is None and not snapshot.target.new_thread:
        thread_event_id = snapshot.target.thread_id
    visible_thread_id = None if snapshot.target.silent else thread_event_id

    def record(matrix_event_id: str | None) -> None:
        # The upstream ID is only unique within a replay window; distinct accepted sends have distinct Matrix IDs.
        failed = matrix_event_id is None
        key = (snapshot.uid, "failed", uuid4().hex) if failed else (snapshot.uid, "delivered", matrix_event_id)
        record_activity(
            config,
            runtime_paths,
            ActivityContext(snapshot.target.agent, snapshot.owner_user_id, room_id, thread_event_id, matrix_event_id),
            "external_trigger",
            key,
            "failed" if failed else "completed",
            "External trigger delivery",
        )

    event_id = None
    try:
        latest_event_id = None
        if visible_thread_id is not None:
            latest_event_id = await conversation_reader.latest_thread_event_id(
                room_id=room_id,
                thread_id=visible_thread_id,
            )

        plain_target, mentioned_user_ids, markdown_target = format_entity_mention(
            snapshot.target.agent,
            config,
            runtime_paths,
        )
        plain_text = _build_external_trigger_text(plain_target, payload, draft_only=snapshot.target.draft_only)
        markdown_text = _build_external_trigger_text(markdown_target, payload, draft_only=snapshot.target.draft_only)
        extra_content = _external_trigger_content_metadata(
            snapshot,
            payload,
            per_fire_root=snapshot.target.new_thread and continue_thread_event_id is None,
        )
        if snapshot.target.silent:
            extra_content.update(
                message_builder.silent_wake_extra_content(
                    snapshot.trigger_id,
                    snapshot.description.strip() or payload.title or payload.kind,
                    thread_event_id,
                ),
            )
        content = message_builder.build_message_content(
            body=plain_text,
            formatted_body=message_builder.markdown_to_html(markdown_text),
            mentioned_user_ids=mentioned_user_ids,
            thread_event_id=visible_thread_id,
            latest_thread_event_id=latest_event_id,
            extra_content=extra_content,
        )

        if snapshot.target.reopen_on_fire and visible_thread_id is not None:
            try:
                await reopen_thread_if_resolved(
                    client,
                    room_id,
                    visible_thread_id,
                    requester_user_id=snapshot.owner_user_id,
                    no_tools=snapshot.target.draft_only,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to auto-reopen resolved thread before external trigger delivery",
                    trigger_id=snapshot.trigger_id,
                    room_id=room_id,
                    thread_id=visible_thread_id,
                    exc_info=True,
                )
                if snapshot.target.draft_only:
                    if isinstance(exc, ThreadTagsPermissionError):
                        msg = "External trigger cannot reopen resolved thread due to insufficient permissions"
                        raise ExternalTriggerReopenPermissionError(msg) from exc
                    return None

        delivered = await send_matrix_message(
            client,
            room_id,
            content,
            provenance=TurnSource(
                TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}), no_tools=snapshot.target.draft_only),
            ),
            message_type=message_builder.wake_event_type(silent=snapshot.target.silent),
        )
        event_id = None if delivered is None else delivered.event_id
    finally:
        record(event_id)
    return event_id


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
    content = message_builder.build_message_content(
        body=text,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content={
            "msgtype": "m.notice",
            SKIP_MENTIONS_KEY: True,
            "m.mentions": {},
            EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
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
    room_state = await read_room_state(client, snapshot.resolved_room_id, event_types=("m.room.member",))
    if room_state is None:
        return None
    room_state.require_fetched("m.room.member")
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
        EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
        _EXTERNAL_TRIGGER_KIND_KEY: payload.kind,
        _EXTERNAL_TRIGGER_EVENT_ID_KEY: payload.event_id,
    }
    if per_fire_root:
        metadata[PER_FIRE_THREAD_ROOT_KEY] = True
    return metadata
