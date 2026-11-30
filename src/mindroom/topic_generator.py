"""Choose topics for managed Matrix rooms, from config or generated with AI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
from pydantic import BaseModel, Field

from mindroom.agent_loop.helper import complete_prompt
from mindroom.entity_resolution import configured_routable_entity_names_for_room
from mindroom.helper_usage import record_system_usage
from mindroom.logging_config import get_logger
from mindroom.matrix import state as matrix_state
from mindroom.matrix.room_reconciliation import RoomStateSnapshot, read_state_event
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.providers import registry as provider_registry
from mindroom.room_model_policy import (
    active_lock_policy,
    redirect_model_for_policy,
    refresh_joined_room_model_lock,
    resolve_origin_rooms_policy,
    room_model_policy_scope,
)

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)


class _RoomTopic(BaseModel):
    """Structured room topic response."""

    topic: str = Field(description="The room topic - concise, informative, with emoji")


def _configured_entity_display_names_for_room(
    room_key: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Return configured agent and team display names for one room key or ID."""
    room_id = matrix_state.get_room_id(room_key, runtime_paths) or room_key
    return [
        config.entity_display_name(entity_name) or entity_name
        for entity_name in configured_routable_entity_names_for_room(config, room_id, runtime_paths)
    ]


def configured_room_topic(room_key: str, config: Config) -> str | None:
    """Return the room's configured description to use as its topic, or None when it has none."""
    room_config = config.rooms.get(room_key)
    return (room_config.description.strip() or None) if room_config is not None else None


async def generate_room_topic_ai(
    room_key: str,
    room_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None = None,
) -> str | None:
    """Generate a contextual topic for a room from its key, name, and configured agents and teams, or None on failure."""
    configured_entity_list = ", ".join(
        _configured_entity_display_names_for_room(room_key, config, runtime_paths),
    )

    prompt = f"""Generate a concise, informative room topic for a MindRoom Matrix room.

Context about MindRoom:
MindRoom is a platform that frees AI agents from being trapped in single apps. Key features:
- AI agents with persistent memory that work across all platforms (Slack, Discord, Telegram, WhatsApp)
- Agents collaborate naturally in threads and remember everything across sessions
- Built on Matrix protocol for secure, federated communication
- 100+ integrations with tools like Gmail, GitHub, Spotify, Home Assistant
- Self-hosted or cloud options with military-grade encryption

Room details:
- Room key/alias: {room_key}
- Room name: {room_name}
- Configured agents and teams: {configured_entity_list or "No specific agents or teams configured yet"}

Create a topic that:
1. Describes the room's purpose based on its name
2. Mentions the AI agents, teams, or capabilities available
3. Highlights MindRoom's persistent memory or cross-platform nature when relevant
4. Is welcoming and informative
5. Uses 1-2 relevant emojis
6. Is under 100 characters
7. Follows this format: [emoji] [Description] • [Capabilities/Purpose]

Examples:
- 💻 Development Hub • AI agents that remember your code patterns across sessions
- 📊 Analysis Center • Persistent insights with cross-platform data access
- 🏠 Main Lobby • Your AI team headquarters with continuous memory
- 💰 Finance Room • AI agents tracking markets 24/7 with full context
- 🔬 Research Lab • Collaborative AI exploration with shared knowledge

Generate the topic:"""

    room_id = room_id or matrix_state.get_room_id(room_key, runtime_paths) or room_key
    with room_model_policy_scope(
        resolve_origin_rooms_policy(config, runtime_paths, tuple(dict.fromkeys((room_id, room_key)))),
    ):
        policy = active_lock_policy()
        if policy is not None and policy.is_fail_closed:
            return None
        model_name = "default"
        if policy is not None and not policy.allows_model(model_name):
            model_name = redirect_model_for_policy(config, runtime_paths, room_id, policy)
        provider = provider_registry.build_model_provider(config, runtime_paths, model_name)
        try:
            response = await complete_prompt(
                provider,
                prompt,
                instructions=["Generate contextual room topics"],
                schema=_RoomTopic,
            )
        except Exception:
            logger.exception("room_topic_generation_failed", room_key=room_key)
            return None
    await record_system_usage(response.usage, runtime_paths=runtime_paths, kind="room_topic")
    content = response.content
    if not isinstance(content, _RoomTopic):
        logger.warning(
            "room_topic_generation_unexpected_type",
            room_key=room_key,
            content_type=type(content).__name__,
        )
        return str(content) if content else None
    return content.topic


async def ensure_room_has_topic(
    client: nio.AsyncClient,
    room_id: str,
    room_key: str,
    room_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> bool:
    """Ensure a room has a topic, using the configured description or generating one if needed.

    ``snapshot`` is the complete pass-local room state when reconciliation already read it. Returns True when the
    topic was set or already exists, and False on error.
    """
    response = await read_state_event(client, room_id, "m.room.topic", snapshot=snapshot)
    if isinstance(response, nio.RoomGetStateEventResponse) and response.content.get("topic"):
        logger.debug(
            "room_topic_already_present",
            room_id=room_id,
            room_key=room_key,
            topic=response.content["topic"],
        )
        return True

    topic = configured_room_topic(room_key, config)
    if topic is None:
        logger.info("generate_room_topic", room_id=room_id, room_key=room_key, room_name=room_name)
        # Reconciliation can run before the client's first sync; its live state snapshot proves the join instead.
        membership = snapshot.events.get(("m.room.member", client.user_id), {}) if snapshot is not None else {}
        joined_rooms = (room_id,) if membership.get("membership") == "join" else None
        if await refresh_joined_room_model_lock(runtime_paths, room_id, client, joined_rooms=joined_rooms):
            topic = await generate_room_topic_ai(room_key, room_name, config, runtime_paths, room_id=room_id)
        if topic is None:
            logger.warning("generate_room_topic_failed", room_id=room_id, room_key=room_key)
            return False

        # Generation can take seconds; a human topic added meanwhile must win.
        response = await read_state_event(client, room_id, "m.room.topic")
        if isinstance(response, nio.RoomGetStateEventResponse):
            if response.content.get("topic"):
                return True
        elif state_failure(response) is not StateFailure.MISSING:
            logger.warning("room_topic_recheck_failed", room_id=room_id, error=str(response))
            return False

    # Set the topic
    response = await client.room_put_state(
        room_id=room_id,
        event_type="m.room.topic",
        content={"topic": topic},
    )

    if isinstance(response, nio.RoomPutStateResponse):
        logger.info("room_topic_set", room_id=room_id, room_key=room_key, topic=topic)
        return True

    logger.warning("set_room_topic_failed", room_id=room_id, room_key=room_key, error=str(response))
    return False
