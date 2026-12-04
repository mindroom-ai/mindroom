"""Matrix dispatch executor for accepted external triggers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from mindroom.constants import (
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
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
from mindroom.matrix.message_builder import build_message_content, markdown_to_html
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.thread_tags import reopen_thread_if_resolved

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.external_triggers.models import ExternalTriggerPayload
    from mindroom.external_triggers.store import TriggerDeliverySnapshot
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot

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
    if thread_event_id is not None:
        latest_thread_event_id = await conversation_reader.latest_thread_event_id(
            room_id=room_id,
            thread_id=thread_event_id,
        )

    content = build_trigger_mention_message_content(
        target_agent=snapshot.target.agent,
        build_body=lambda target_text: _build_external_trigger_text(target_text, payload),
        owner_user_id=snapshot.owner_user_id,
        source_kind=EXTERNAL_TRIGGER_SOURCE_KIND,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        per_fire_root=snapshot.target.new_thread and continue_thread_event_id is None,
        extra_content={
            _EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
            _EXTERNAL_TRIGGER_KIND_KEY: payload.kind,
            _EXTERNAL_TRIGGER_EVENT_ID_KEY: payload.event_id,
        },
        config=config,
        runtime_paths=runtime_paths,
    )
    await maybe_reopen_trigger_thread(
        client=client,
        room_id=room_id,
        thread_id=thread_event_id,
        reopen_on_fire=snapshot.target.reopen_on_fire,
        owner_user_id=snapshot.owner_user_id,
        trigger_id=snapshot.trigger_id,
        trigger_kind_label="external",
    )

    delivered = await send_matrix_message(client, room_id, content, provenance=SYSTEM_OUTPUT)
    if delivered is None:
        return None
    return delivered.event_id


def build_trigger_mention_message_content(
    *,
    target_agent: str,
    build_body: Callable[[str], str],
    owner_user_id: str,
    source_kind: str,
    thread_event_id: str | None,
    latest_thread_event_id: str | None,
    per_fire_root: bool,
    extra_content: Mapping[str, Any],
    config: Config,
    runtime_paths: RuntimePaths,
) -> dict[str, Any]:
    """Build mention-formatted Matrix content for one direct or reactive trigger delivery."""
    plain_target, mentioned_user_ids, markdown_target = format_entity_mention(target_agent, config, runtime_paths)
    metadata: dict[str, Any] = {
        ORIGINAL_SENDER_KEY: owner_user_id,
        SOURCE_KIND_KEY: source_kind,
        **extra_content,
    }
    if per_fire_root:
        metadata[PER_FIRE_THREAD_ROOT_KEY] = True
    return build_message_content(
        body=build_body(plain_target),
        formatted_body=markdown_to_html(build_body(markdown_target)),
        mentioned_user_ids=mentioned_user_ids,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content=metadata,
    )


async def maybe_reopen_trigger_thread(
    *,
    client: nio.AsyncClient,
    room_id: str,
    thread_id: str | None,
    reopen_on_fire: bool,
    owner_user_id: str,
    trigger_id: str,
    trigger_kind_label: str,
    reopen_fn: Callable[..., Awaitable[object]] | None = None,
) -> None:
    """Best-effort auto-reopen of a resolved target thread before trigger delivery."""
    if not reopen_on_fire or thread_id is None:
        return
    reopen = reopen_thread_if_resolved if reopen_fn is None else reopen_fn
    try:
        await reopen(client, room_id, thread_id, requester_user_id=owner_user_id)
    except Exception:
        logger.warning(
            f"Failed to auto-reopen resolved thread before {trigger_kind_label} trigger delivery",
            trigger_id=trigger_id,
            room_id=room_id,
            thread_id=thread_id,
            exc_info=True,
        )


def build_trigger_health_notice_content(
    *,
    trigger_id: str,
    status: Literal["failed", "recovered"],
    body: str,
    thread_event_id: str | None,
    latest_thread_event_id: str | None,
    extra_content: Mapping[str, Any],
    error_code: str | None = None,
    detail: str | None = None,
    formatted_body: str | None = None,
) -> dict[str, Any]:
    """Build passive m.notice Matrix content for direct heartbeat and reactive health notices."""
    health: dict[str, str] = {"status": status, "trigger_id": trigger_id}
    if error_code:
        health["error_code"] = error_code
    if detail:
        health["detail"] = detail
    return build_message_content(
        body=body,
        formatted_body=formatted_body,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content={
            "msgtype": "m.notice",
            SKIP_MENTIONS_KEY: True,
            "m.mentions": {},
            **extra_content,
            SOURCE_KIND_KEY: TRIGGER_HEALTH_SOURCE_KIND,
            TRIGGER_HEALTH_KEY: health,
        },
    )


def is_trigger_owner_joined_in_state(
    room_state: RoomStateSnapshot,
    *,
    owner_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether any equivalent Matrix ID for ``owner_user_id`` is joined in ``room_state``."""
    return any(
        room_state.events.get(("m.room.member", user_id), {}).get("membership") == "join"
        for user_id in equivalent_requester_ids(owner_user_id, config, runtime_paths)
    )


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
    content = build_trigger_health_notice_content(
        trigger_id=snapshot.trigger_id,
        status=status,
        body=text,
        thread_event_id=thread_event_id,
        latest_thread_event_id=latest_thread_event_id,
        extra_content={
            _EXTERNAL_TRIGGER_ID_KEY: snapshot.trigger_id,
            _EXTERNAL_TRIGGER_KIND_KEY: HEARTBEAT_TRIGGER_KIND,
        },
        error_code=error_code,
        detail=detail,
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
    return is_trigger_owner_joined_in_state(
        room_state,
        owner_user_id=snapshot.owner_user_id,
        config=config,
        runtime_paths=runtime_paths,
    )
