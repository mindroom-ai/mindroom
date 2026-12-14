"""Native Matrix room introspection, agent discovery, and history actions."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import asdict, replace
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import nio
from aiohttp import ClientError

from mindroom.custom_tools.attachment_helpers import resolve_requested_room_id, room_access_allowed
from mindroom.custom_tools.matrix_agent_discovery import CONTACT_STATUS_UNAVAILABLE, available_room_agents
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.matrix_room_threads import list_all_rooms_threads, list_room_threads
from mindroom.custom_tools.room_read_history import (
    HISTORY_SCOPED_STATE_TYPES,
    read_history_scoped_state_content,
    read_room_history_window,
)
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.client_visible_messages import message_preview
from mindroom.matrix.filtered_state import AUTHORIZATION_STATE_TYPES, read_filtered_room_state
from mindroom.matrix.joined_members import read_joined_members
from mindroom.tool_system.authoring import Toolkit

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MatrixRoomTools"]


class MatrixRoomTools(Toolkit):
    """Native Matrix room introspection actions."""

    _rate_limit_lock: ClassVar[Lock] = Lock()
    _recent_actions: ClassVar[dict[tuple[str, str, str], deque[float]]] = defaultdict(deque)
    _RATE_LIMIT_WINDOW_SECONDS: ClassVar[float] = 30.0
    _RATE_LIMIT_MAX_ACTIONS: ClassVar[int] = 20
    _DEFAULT_THREAD_LIMIT: ClassVar[int] = 20
    _MAX_THREAD_LIMIT: ClassVar[int] = 50
    _MAX_STATE_EVENTS: ClassVar[int] = 100

    def __init__(self) -> None:
        super().__init__(
            name="matrix_room",
            tools=[self.matrix_room],
        )

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("matrix_room", status, **kwargs)

    @classmethod
    def _thread_limit(cls, limit: int | None) -> int:
        """Clamp thread limit to [1, 50], defaulting to 20."""
        if limit is None:
            return cls._DEFAULT_THREAD_LIMIT
        return max(1, min(limit, cls._MAX_THREAD_LIMIT))

    @classmethod
    def _check_rate_limit(
        cls,
        context: ToolRuntimeContext,
        room_id: str,
    ) -> str | None:
        return check_rate_limit(
            lock=cls._rate_limit_lock,
            recent_actions=cls._recent_actions,
            window_seconds=cls._RATE_LIMIT_WINDOW_SECONDS,
            max_actions=cls._RATE_LIMIT_MAX_ACTIONS,
            tool_name="matrix_room",
            context=context,
            room_id=room_id,
        )

    @staticmethod
    def _transport_error_message(exc: TimeoutError | ClientError) -> str:
        detail = str(exc).strip()
        suffix = f": {detail}" if detail else ""
        return f"Matrix request failed ({type(exc).__name__}){suffix}."

    async def _room_info(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
    ) -> str:
        cached_room: nio.MatrixRoom | None = context.client.rooms.get(room_id)
        if cached_room is None:
            return self._payload(
                "error",
                action="room_info",
                room_id=room_id,
                message="Room not found in client state.",
            )

        power_levels = cached_room.power_levels
        power_summary: dict[str, Any] = {}
        if power_levels is not None:
            power_summary = {
                "ban": power_levels.defaults.ban,
                "invite": power_levels.defaults.invite,
                "kick": power_levels.defaults.kick,
                "redact": power_levels.defaults.redact,
                "state_default": power_levels.defaults.state_default,
                "events_default": power_levels.defaults.events_default,
                "users_default": power_levels.defaults.users_default,
            }

        creator: str | None = None
        try:
            create_response = await context.client.room_get_state_event(room_id, "m.room.create")
        except (ClientError, TimeoutError):
            create_response = None
        if isinstance(create_response, nio.RoomGetStateEventResponse):
            content = create_response.content
            creator = content.get("creator") if isinstance(content, dict) else None

        return self._payload(
            "ok",
            action="room_info",
            room_id=room_id,
            thread_id=context.resolved_thread_id if room_id == context.room_id else None,
            reply_to_event_id=context.reply_to_event_id if room_id == context.room_id else None,
            requester_id=context.requester_id,
            agent_name=context.agent_name,
            name=cached_room.name,
            topic=cached_room.topic,
            member_count=cached_room.member_count,
            encrypted=cached_room.encrypted,
            join_rule=cached_room.join_rule,
            canonical_alias=cached_room.canonical_alias,
            room_version=cached_room.room_version,
            guest_access=cached_room.guest_access,
            power_levels_summary=power_summary,
            creator=creator,
        )

    async def _members(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
    ) -> str:
        try:
            response = await read_joined_members(context.client, room_id)
        except (ClientError, TimeoutError) as exc:
            return self._payload(
                "error",
                action="members",
                room_id=room_id,
                message=self._transport_error_message(exc),
            )
        if not isinstance(response, nio.JoinedMembersResponse):
            return self._payload(
                "error",
                action="members",
                room_id=room_id,
                message=f"Failed to fetch members: {response}",
            )

        cached_room: nio.MatrixRoom | None = context.client.rooms.get(room_id)
        power_levels = cached_room.power_levels if cached_room is not None else None

        members_list: list[dict[str, Any]] = []
        for member in response.members:
            member_info: dict[str, Any] = {
                "user_id": member.user_id,
                "display_name": member.display_name,
                "avatar_url": member.avatar_url,
            }
            if power_levels is not None:
                member_info["power_level"] = power_levels.get_user_level(member.user_id)
            members_list.append(member_info)

        return self._payload(
            "ok",
            action="members",
            room_id=room_id,
            count=len(members_list),
            members=members_list,
        )

    async def _state_event(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str,
        state_key: str,
    ) -> str:
        if event_type in HISTORY_SCOPED_STATE_TYPES:
            content = await read_history_scoped_state_content(context, room_id, event_type, state_key)
            return self._payload(
                "ok" if isinstance(content, dict) else "error",
                action="state",
                room_id=room_id,
                event_type=event_type,
                state_key=state_key,
                **({"content": content} if isinstance(content, dict) else {"message": "Failed to fetch state event."}),
            )
        try:
            response = await context.client.room_get_state_event(
                room_id,
                event_type,
                state_key,
            )
        except (ClientError, TimeoutError) as exc:
            return self._payload(
                "error",
                action="state",
                room_id=room_id,
                event_type=event_type,
                state_key=state_key,
                message=self._transport_error_message(exc),
            )
        if isinstance(response, nio.RoomGetStateEventResponse):
            return self._payload(
                "ok",
                action="state",
                room_id=room_id,
                event_type=event_type,
                state_key=state_key,
                content=response.content,
            )
        return self._payload(
            "error",
            action="state",
            room_id=room_id,
            event_type=event_type,
            state_key=state_key,
            message=f"Failed to fetch state event: {response}",
        )

    async def _state(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str | None,
        state_key: str | None,
    ) -> str:
        if event_type is not None and state_key is not None:
            return await self._state_event(
                context,
                room_id=room_id,
                event_type=event_type,
                state_key=state_key,
            )

        error_extra: dict[str, object] = {"event_type": event_type} if event_type is not None else {}
        try:
            response = await (
                context.client.room_get_state(room_id)
                if event_type is None
                else read_filtered_room_state(context.client, room_id, (*AUTHORIZATION_STATE_TYPES, event_type))
            )
        except (ClientError, TimeoutError) as exc:
            return self._payload(
                "error",
                action="state",
                room_id=room_id,
                **error_extra,
                message=self._transport_error_message(exc),
            )
        if not isinstance(response, nio.RoomGetStateResponse):
            return self._payload(
                "error",
                action="state",
                room_id=room_id,
                **error_extra,
                message=f"Failed to fetch room state: {response}",
            )

        window = await read_room_history_window(context, room_id, state_response=response)
        visible_events = await window.filter_state_events(
            event
            for event in response.events
            if isinstance(event, dict) and (event_type is None or event.get("type") == event_type)
        )
        if event_type is not None:
            matching_events = [
                {
                    "state_key": event_dict.get("state_key", ""),
                    "content": event_dict.get("content", {}),
                }
                for event_dict in visible_events
            ]
            return self._payload(
                "ok",
                action="state",
                room_id=room_id,
                event_type=event_type,
                count=len(matching_events),
                events=matching_events,
            )

        state_events: list[dict[str, Any]] = []
        type_counts: dict[str, int] = defaultdict(int)
        for event_dict in visible_events:
            etype = event_dict.get("type", "")
            type_counts[etype] += 1
            if etype == "m.room.member":
                continue
            if len(state_events) >= self._MAX_STATE_EVENTS:
                continue
            content = event_dict.get("content", {})
            state_events.append(
                {
                    "type": etype,
                    "state_key": event_dict.get("state_key", ""),
                    "content_preview": message_preview(json.dumps(content)),
                },
            )

        state_summary = dict(sorted(type_counts.items()))

        return self._payload(
            "ok",
            action="state",
            room_id=room_id,
            count=len(state_events),
            state_summary=state_summary,
            events=state_events,
        )

    async def matrix_room(  # noqa: C901, PLR0911
        self,
        action: Literal["room_info", "members", "agents", "threads", "state"] = "room_info",
        room_id: str | None = None,
        limit: int | None = None,
        event_type: str | None = None,
        state_key: str | None = None,
        page_token: str | None = None,
        include_summaries: bool = False,
        workflow: Literal["needs_you", "working", "later", "all"] | None = None,
    ) -> str:
        """Inspect Matrix room metadata, available agents, members, threads, and state (`room_id` defaults to current room).

        Target another room by ID, alias, configured room key, or joined-room display name.

        Actions:
        - room_info: Room metadata + current thread_id, reply_to_event_id, requester_id, agent_name.
        - members: Joined members with display names and power levels.
        - agents: Agents/teams available to this requester (name, matrix_user_id, description, thread_mode). Message via `matrix_message(action="send", recipient=name, message="...")` (separate from `run_subagent` allowlist).
        - threads: Paginated thread roots (`limit` default 20/max 50, `page_token` from `next_token`). Includes reply-less top-level roots unless `io.mindroom.thread_mode` is `room`. `include_summaries=True` adds `summary`/`summary_pinned` (omitted when full history is unavailable; reads every thread—use only when needed). `workflow` labels rows (`needs_you`/`working`/`later`/`done`) and filters by `needs_you`, `working`, `later`, or `all` (use `workflow="all"` to include `done`): `needs_you` has `why` = `approval`|`question` (waiting on the requester; lead with these) or `your_turn` (idle: the requester's move, not yours); `later` has `back_at` (ms when known). Filters scan multiple pages within a budget; `has_more` means more search remains, even on a short page. Follow `next_token` with the same workflow. `room_id="all"` searches shared rooms within a shared budget, without page tokens.
        - state: Without `event_type`, summary of all state events (`m.room.member` elided); `event_type` alone lists all events of that type with full `content`; `event_type` + `state_key` (including `""`) fetches one specific state event.
        """
        if isinstance(context := tool_context_or_error(self._payload, "Matrix room"), str):
            return context

        context = replace(context, config=context.current_config, config_provider=None)
        if action == "threads" and (room_id or "").strip() == "all":
            message = self._check_rate_limit(context, context.room_id)
            if message is None and (page_token or "").strip():
                message = "page_token cannot be used with room_id='all'; name one room to page through it."
            if message is not None:
                return self._payload("error", action="threads", room_id="all", message=message)
            return await list_all_rooms_threads(
                context,
                limit=self._thread_limit(limit),
                include_summaries=include_summaries,
                workflow=workflow,
            )
        resolved_room_id, room_error = await resolve_requested_room_id(context, room_id, contact_room_ok=True)
        if room_error is not None or resolved_room_id is None:
            return self._payload("error", action=action, message=room_error)
        try:
            allowed = await room_access_allowed(context, resolved_room_id, contact_room_ok=True)
            access_error = None if allowed else "Not authorized to access the target room."
        except (OSError, ValueError):
            access_error = CONTACT_STATUS_UNAVAILABLE
        if (error := access_error or self._check_rate_limit(context, resolved_room_id)) is not None:
            return self._payload("error", action=action, room_id=resolved_room_id, message=error)

        if action == "room_info":
            return await self._room_info(context, room_id=resolved_room_id)
        if action == "members":
            return await self._members(context, room_id=resolved_room_id)
        if action == "agents":
            agents = await available_room_agents(context, resolved_room_id)
            status, fields = (
                ("error", {"message": CONTACT_STATUS_UNAVAILABLE})
                if agents is None
                else ("ok", {"agents": [asdict(agent) for agent in agents]})
            )
            return self._payload(status, action=action, room_id=resolved_room_id, **fields)
        if action == "threads":
            return await list_room_threads(
                context,
                room_id=resolved_room_id,
                limit=self._thread_limit(limit),
                page_token=(page_token or "").strip() or None,
                include_summaries=include_summaries,
                workflow=workflow,
            )
        return await self._state(
            context,
            room_id=resolved_room_id,
            event_type=(event_type or "").strip() or None,
            state_key=None if state_key is None else state_key.strip(),
        )
