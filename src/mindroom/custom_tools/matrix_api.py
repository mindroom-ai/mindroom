"""Low-level Matrix room/event/state API tool for agents."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

import nio

from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.room_read_history import (
    HISTORY_SCOPED_STATE_TYPES,
    read_history_scoped_state_content,
    read_room_history_window,
)
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import send_room_event_result
from mindroom.matrix.client_room_admin import room_admin_power_user
from mindroom.matrix.inline_media import strip_inline_media_from_content
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.reserved_content import MINDROOM_RESERVED_PREFIXES, reserved_content_keys
from mindroom.matrix.room_thread_pages import MAX_FILTERED_THREADS_PAGES
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix.thread_mutation_impact import (
    event_thread_membership_known,
    redaction_thread_membership_known,
)
from mindroom.matrix_identifiers import has_agent_username
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_access_checked_requester_id,
    is_human_requester_id,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.events import tool_markers_in_text
from mindroom.tools.native_helpers import validate_action_params

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["MatrixApiTools"]

logger = get_logger(__name__)


class _MatrixSearchError(nio.ErrorResponse):
    """Matrix search request failed or returned malformed data."""


@dataclass
class _MatrixSearchResponse(nio.Response):
    """Parsed subset of Matrix room-event search results."""

    count: int
    next_batch: str | None
    results: list[dict[str, object]]

    @staticmethod
    def _malformed_response_error() -> _MatrixSearchError:
        return _MatrixSearchError("Malformed Matrix search response.")

    @staticmethod
    def _matrix_error_from_dict(parsed_dict: dict[Any, Any]) -> _MatrixSearchError:
        error_response = nio.ErrorResponse.from_dict(parsed_dict)
        return _MatrixSearchError(
            error_response.message,
            error_response.status_code,
            error_response.retry_after_ms,
            error_response.soft_logout,
        )

    @classmethod
    def from_dict(
        cls,
        parsed_dict: dict[Any, Any],
    ) -> _MatrixSearchResponse | _MatrixSearchError:
        """Parse one Matrix search payload or normalize one Matrix error payload."""
        if not isinstance(parsed_dict, dict):
            return cls._malformed_response_error()

        search_categories = parsed_dict.get("search_categories")
        if search_categories is None:
            return cls._matrix_error_from_dict(parsed_dict)
        if not isinstance(search_categories, dict):
            return cls._malformed_response_error()

        room_events = search_categories.get("room_events")
        if not isinstance(room_events, dict):
            return cls._malformed_response_error()

        count = room_events.get("count")
        next_batch = room_events.get("next_batch")
        results = room_events.get("results", [])
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or (next_batch is not None and not isinstance(next_batch, str))
            or not isinstance(results, list)
            or any(not isinstance(result, dict) for result in results)
        ):
            return cls._malformed_response_error()

        return cls(
            count=count,
            next_batch=next_batch,
            results=results,
        )


_SearchKey = Literal["content.body", "content.name", "content.topic"]


def _prepare_ranked_search_replay(
    filter_payload: dict[str, object],
    *,
    server_limit: int,
    response_size: int,
    seen_foreign_rooms: set[str],
    excluded_rooms: set[str],
) -> int | None:
    """Adjust the wire filter and return the next limit, or None when there is nothing left to try."""
    not_rooms = filter_payload.get("not_rooms", [])
    if isinstance(not_rooms, list) and (new_foreign := seen_foreign_rooms - excluded_rooms):
        filter_payload["not_rooms"] = [*not_rooms, *sorted(new_foreign)]
        excluded_rooms.update(new_foreign)
        return server_limit
    if response_size >= server_limit:
        # A full cursorless page may have cut off lower-ranked visible hits in the same room.
        server_limit *= 2
        filter_payload["limit"] = server_limit
        return server_limit
    return None


class MatrixApiTools(Toolkit):
    """Expose a small low-level Matrix API surface to agents."""

    _rate_limit_lock: ClassVar[Lock] = Lock()
    _recent_write_units: ClassVar[dict[tuple[str, str, str], deque[float]]] = defaultdict(deque)
    _RATE_LIMIT_WINDOW_SECONDS: ClassVar[float] = 60.0
    _RATE_LIMIT_MAX_UNITS: ClassVar[int] = 8
    _READ_ALLOWED: ClassVar[dict[str, frozenset[str]]] = {
        "get_state": frozenset({"room_id", "event_type", "state_key"}),
        "get_event": frozenset({"room_id", "event_id"}),
        "search": frozenset(
            {"room_id", "search_term", "keys", "order_by", "limit", "next_batch", "filter", "event_context"},
        ),
    }
    _WRITE_ALLOWED: ClassVar[dict[str, frozenset[str]]] = {
        "send_event": frozenset({"room_id", "event_type", "content", "dry_run"}),
        "put_state": frozenset({"room_id", "event_type", "content", "state_key", "dry_run", "allow_dangerous"}),
        "redact": frozenset({"room_id", "event_id", "reason", "dry_run", "allow_dangerous"}),
    }
    _WRITE_ACTION_WEIGHTS: ClassVar[dict[str, int]] = {
        "send_event": 1,
        "put_state": 2,
        "redact": 2,
    }
    _HARD_BLOCKED_STATE_TYPES: ClassVar[frozenset[str]] = frozenset({"m.room.create"})
    _DANGEROUS_STATE_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            "m.room.power_levels",
            "m.room.encryption",
            "m.room.server_acl",
            "m.room.join_rules",
            "m.room.history_visibility",
            "m.room.guest_access",
            "m.room.member",
            "m.room.canonical_alias",
            "m.room.tombstone",
            "m.room.third_party_invite",
        },
    )
    _SEARCH_ALLOWED_KEYS: ClassVar[tuple[str, ...]] = get_args(_SearchKey)
    _SEARCH_ALLOWED_ORDER_BY: ClassVar[frozenset[str]] = frozenset({"rank", "recent"})
    _SEARCH_LIMIT_CAP: ClassVar[int] = 50
    _SEARCH_SNIPPET_MAX_CHARS: ClassVar[int] = 200

    def __init__(self) -> None:
        super().__init__(name="matrix_api")

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("matrix_api", status, **kwargs)

    @classmethod
    def _error_payload(
        cls,
        *,
        action: str,
        message: str,
        response: object | None = None,
        **kwargs: object,
    ) -> str:
        payload: dict[str, object] = {
            "action": action,
            "message": message,
            **kwargs,
        }
        normalized_response, status_code = cls._normalize_response(response)
        if normalized_response is not None:
            payload["response"] = normalized_response
        if status_code is not None:
            payload["status_code"] = status_code
        return cls._payload("error", **payload)

    @classmethod
    def _normalize_response(
        cls,
        response: object | None,
    ) -> tuple[str | None, str | None]:
        if response is None:
            return None, None
        if isinstance(response, nio.ErrorResponse):
            return str(response), response.status_code
        if isinstance(response, Exception):
            detail = str(response)
            return (
                f"{type(response).__name__}: {detail}" if detail else type(response).__name__,
                None,
            )
        return str(response), None

    @staticmethod
    def _resolve_room_id(
        context: ToolRuntimeContext,
        room_id: str | None,
    ) -> tuple[str, str | None]:
        if room_id is None:
            return context.room_id, None
        normalized_room_id = room_id.strip()
        if not normalized_room_id:
            return normalized_room_id, "room_id must be omitted or a non-empty Matrix room ID string."
        if not normalized_room_id.startswith("!"):  # room version 12 IDs carry no ":server" part
            return normalized_room_id, "room_id must be a Matrix room ID starting with !, not an alias."
        return normalized_room_id, None

    @staticmethod
    def _validate_non_empty_string(
        value: str | None,
        *,
        field_name: str,
    ) -> tuple[str | None, str | None]:
        normalized_value = (value or "").strip()
        if not normalized_value:
            return None, f"{field_name} is required and must be a non-empty string."
        return normalized_value, None

    @staticmethod
    def _validate_content(
        content: dict[str, object] | None,
        plugin_namespaces: tuple[str, ...],
    ) -> tuple[dict[str, object] | None, str | None]:
        if content is None:
            return None, "content must be a JSON object (dict)."
        try:
            json.dumps(content, sort_keys=True)
        except (TypeError, ValueError) as exc:
            return None, f"content must be JSON-serializable: {exc}"
        reserved_keys = reserved_content_keys(content, MINDROOM_RESERVED_PREFIXES)
        if reserved_keys:
            return None, (
                f"content must not set MindRoom-reserved keys ({', '.join(reserved_keys)}); "
                "they carry runtime trust metadata such as the relayed requester identity."
            )
        plugin_keys = reserved_content_keys(content, plugin_namespaces)
        if plugin_keys:
            return None, (
                f"content must not set plugin-reserved keys ({', '.join(plugin_keys)}); "
                "a plugin reserves their namespace for content only it writes."
            )
        return content, None

    @classmethod
    def _reserved_event_type_error(
        cls,
        *,
        action: str,
        room_id: str,
        event_type: str,
        plugin_namespaces: tuple[str, ...],
        state_key: str | None = None,
    ) -> str | None:
        """Reject writes to event types MindRoom's own runtime or a plugin owns and reads back.

        A runtime-owned event is an instruction, not a message: a scheduled
        task's state event names the requester its fire will later speak for.
        Rejecting reserved content keys is not enough, because such a payload
        can carry the identity inside a field of its own -- so the model must
        not be able to author one of these events from the agent's Matrix
        account at all. A plugin's reserved namespaces hold its events alike.
        """
        if event_type.startswith(MINDROOM_RESERVED_PREFIXES):
            reservation = "is reserved for MindRoom runtime state"
        elif event_type.startswith(plugin_namespaces):
            reservation = "is reserved by a plugin"
        else:
            return None
        state_key_payload = {} if state_key is None else {"state_key": state_key}
        return cls._error_payload(
            action=action,
            room_id=room_id,
            event_type=event_type,
            message=f"Event type '{event_type}' {reservation} and cannot be written by a tool.",
            **state_key_payload,
        )

    @classmethod
    def _content_summary(
        cls,
        content: dict[str, object] | None,
    ) -> dict[str, object] | None:
        if content is None:
            return None
        serialized = json.dumps(content, sort_keys=True)
        return {
            "content_keys": sorted(str(key) for key in content),
            "content_bytes": len(serialized.encode("utf-8")),
        }

    @staticmethod
    def _copy_string_keyed_dict(value: object) -> dict[str, object] | None:
        if not isinstance(value, dict):
            return None

        normalized_value: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return None
            normalized_value[key] = item
        return normalized_value

    @classmethod
    def _validate_search_order_by(cls, order_by: str) -> str:
        error_message = "order_by must be one of: rank, recent."
        normalized_order_by = order_by.strip().lower()
        if normalized_order_by not in cls._SEARCH_ALLOWED_ORDER_BY:
            raise ValueError(error_message)
        return normalized_order_by

    @classmethod
    def _validate_search_keys(cls, keys: Sequence[str]) -> list[str]:
        normalized_keys = [key.strip() for key in keys]
        if not all(normalized_keys):
            error_message = "keys must be a list of non-empty strings."
            raise ValueError(error_message)
        invalid_keys = [key for key in normalized_keys if key not in cls._SEARCH_ALLOWED_KEYS]
        if invalid_keys:
            allowed_keys = ", ".join(cls._SEARCH_ALLOWED_KEYS)
            error_message = f"keys entries must be one of: {allowed_keys}."
            raise ValueError(error_message)
        return normalized_keys

    @classmethod
    def _validate_search_limit(cls, limit: int) -> int:
        error_message = f"limit must be an integer between 1 and {cls._SEARCH_LIMIT_CAP}."
        if not 0 < limit <= cls._SEARCH_LIMIT_CAP:
            raise ValueError(error_message)
        return limit

    @classmethod
    def _truncate_snippet(cls, text: object) -> str:
        if not isinstance(text, str):
            return ""
        snippet = " ".join(text.split())
        if len(snippet) <= cls._SEARCH_SNIPPET_MAX_CHARS:
            return snippet
        return f"{snippet[: cls._SEARCH_SNIPPET_MAX_CHARS - 3].rstrip()}..."

    @classmethod
    def _search_snippet_text(cls, content: dict[str, object]) -> str:
        for key in ("body", "name", "topic"):
            value = content.get(key)
            if isinstance(value, str):
                return cls._truncate_snippet(value)
        return ""

    @classmethod
    def _normalize_search_event_payload(
        cls,
        raw_event: object,
    ) -> dict[str, object]:
        raw_event_dict = cls._copy_string_keyed_dict(raw_event) or {}
        event_id = raw_event_dict.get("event_id")
        event_room_id = raw_event_dict.get("room_id")
        sender = raw_event_dict.get("sender")
        event_type = raw_event_dict.get("type")
        content = raw_event_dict.get("content")
        normalized_content = cls._copy_string_keyed_dict(content) or {}
        if has_agent_username(sender):
            # The homeserver chose this hit from the text it holds; the marker lines go back for what is shown.
            normalized_content = tool_markers_in_text(normalized_content)
        return {
            "event_id": event_id if isinstance(event_id, str) else "",
            "room_id": event_room_id if isinstance(event_room_id, str) else "",
            "sender": sender if isinstance(sender, str) else "",
            "origin_server_ts": raw_event_dict.get("origin_server_ts"),
            "type": event_type if isinstance(event_type, str) else "",
            "snippet": cls._search_snippet_text(normalized_content),
        }

    @classmethod
    async def _normalize_search_context_payload(
        cls,
        raw_context: object,
        window: RoomReadHistoryWindow,
        result_sender: object,
        *,
        room_id: str,
    ) -> dict[str, object] | None:
        context_dict = cls._copy_string_keyed_dict(raw_context)
        if context_dict is None:
            return None

        normalized_context: dict[str, object] = {}
        senders = {result_sender}
        for key in ("events_before", "events_after"):
            raw_events = context_dict.get(key)
            events = (
                [
                    cls._normalize_search_event_payload(raw)
                    for raw in raw_events
                    if isinstance(raw, dict) and raw.get("room_id") == room_id and await window.allows_raw_event(raw)
                ]
                if isinstance(raw_events, list)
                else []
            )
            normalized_context[key] = events
            senders.update(event["sender"] for event in events)
        for key in ("start", "end"):
            if isinstance(context_dict.get(key), str):
                normalized_context[key] = context_dict[key]
        profile_info = cls._copy_string_keyed_dict(context_dict.get("profile_info"))
        if profile_info is not None:
            normalized_context["profile_info"] = {
                user_id: normalized_profile
                for user_id, raw_profile in profile_info.items()
                if user_id in senders and (normalized_profile := cls._copy_string_keyed_dict(raw_profile)) is not None
            }
        return normalized_context

    @classmethod
    def _build_search_filter(
        cls,
        *,
        room_id: str,
        raw_filter: dict[str, object] | None,
        limit: int,
    ) -> dict[str, object]:
        if raw_filter is None:
            return {"rooms": [room_id], "limit": limit}

        filter_payload = dict(raw_filter)
        rooms = filter_payload.get("rooms")
        if rooms is None:
            filter_payload["rooms"] = [room_id]
        elif (
            not isinstance(rooms, list)
            or any(not isinstance(entry, str) for entry in rooms)
            or any(entry != room_id for entry in rooms)
        ):
            error_message = "filter.rooms must be omitted or contain only the target room_id."
            raise ValueError(error_message)

        if "limit" in filter_payload:
            error_message = "filter.limit is not supported; use the top-level limit parameter."
            raise ValueError(error_message)
        filter_payload["limit"] = limit
        return filter_payload

    @classmethod
    def _build_search_request_body(
        cls,
        *,
        room_id: str,
        search_term: str | None,
        keys: Sequence[str] | None,
        order_by: str,
        limit: int,
        search_filter: dict[str, object] | None,
        event_context: dict[str, object] | None,
    ) -> dict[str, dict[str, dict[str, object]]]:
        normalized_search_term, search_term_error = cls._validate_non_empty_string(
            search_term,
            field_name="search_term",
        )
        if search_term_error is not None:
            raise ValueError(search_term_error)

        resolved_order_by = cls._validate_search_order_by(order_by)
        resolved_limit = cls._validate_search_limit(limit)

        room_events: dict[str, object] = {
            "search_term": normalized_search_term,
            "filter": cls._build_search_filter(room_id=room_id, raw_filter=search_filter, limit=resolved_limit),
            "order_by": resolved_order_by,
        }
        if keys is not None:
            room_events["keys"] = cls._validate_search_keys(keys)
        if event_context is not None:
            room_events["event_context"] = event_context
        return {"search_categories": {"room_events": room_events}}

    @staticmethod
    def _build_search_path(next_batch: str | None) -> str:
        if next_batch is None:
            return nio.Api._build_path(["search"])
        if not next_batch.strip():
            error_message = "next_batch must be omitted or a non-empty string."
            raise ValueError(error_message)
        return nio.Api._build_path(["search"], {"next_batch": next_batch.strip()})

    @classmethod
    def _check_rate_limit(
        cls,
        context: ToolRuntimeContext,
        room_id: str,
        *,
        action: str,
    ) -> str | None:
        return check_rate_limit(
            lock=cls._rate_limit_lock,
            recent_actions=cls._recent_write_units,
            window_seconds=cls._RATE_LIMIT_WINDOW_SECONDS,
            max_actions=cls._RATE_LIMIT_MAX_UNITS,
            tool_name="matrix_api",
            context=context,
            room_id=room_id,
            weight=cls._WRITE_ACTION_WEIGHTS[action],
            limit_label="matrix_api writes",
            limit_budget_label="units",
        )

    @classmethod
    def _audit_write(
        cls,
        *,
        context: ToolRuntimeContext,
        room_id: str,
        action: str,
        status: str,
        event_type: str | None = None,
        state_key: str | None = None,
        target_event_id: str | None = None,
        reason: str | None = None,
        dangerous: bool | None = None,
        content: dict[str, object] | None = None,
        response: object | None = None,
    ) -> None:
        content_summary = cls._content_summary(content)
        normalized_response, status_code = cls._normalize_response(response)
        logger.warning(
            "matrix_api_write_audit",
            agent=context.agent_name,
            user_id=context.requester_id,
            room_id=room_id,
            action=action,
            status=status,
            event_type=event_type,
            event_id=target_event_id,
            state_key=state_key,
            reason=reason,
            dangerous=dangerous,
            **(content_summary or {}),
            response=normalized_response,
            status_code=status_code,
        )

    @classmethod
    async def _state_write_policy_error(
        cls,
        context: ToolRuntimeContext,
        *,
        action: str,
        room_id: str,
        event_type: str,
        state_key: str,
        allow_dangerous: bool,
    ) -> tuple[str | None, bool]:
        reserved_error = cls._reserved_event_type_error(
            action=action,
            room_id=room_id,
            event_type=event_type,
            plugin_namespaces=context.plugins.reserved_namespaces,
            state_key=state_key,
        )
        if reserved_error is not None:
            return reserved_error, False
        if event_type in cls._HARD_BLOCKED_STATE_TYPES:
            return (
                cls._error_payload(
                    action=action,
                    room_id=room_id,
                    event_type=event_type,
                    state_key=state_key,
                    message=f"State event type '{event_type}' is blocked by matrix_api.",
                ),
                False,
            )
        dangerous = event_type in cls._DANGEROUS_STATE_TYPES
        if dangerous and not allow_dangerous:
            return (
                cls._error_payload(
                    action=action,
                    room_id=room_id,
                    event_type=event_type,
                    state_key=state_key,
                    dangerous=True,
                    message=(
                        f"State event type '{event_type}' is dangerous. "
                        "Re-run with allow_dangerous=true only when you intentionally want to change critical room state; "
                        "the requester must also be a joined room admin in the target room."
                    ),
                ),
                True,
            )
        if dangerous and not await cls._requester_may_write_dangerous_state(context, room_id):
            return (
                cls._error_payload(
                    action=action,
                    room_id=room_id,
                    event_type=event_type,
                    state_key=state_key,
                    dangerous=True,
                    message=(
                        f"State event type '{event_type}' requires the requester to be a joined room admin "
                        "in the target room."
                    ),
                ),
                True,
            )
        return None, dangerous

    @staticmethod
    async def _requester_may_write_dangerous_state(
        context: ToolRuntimeContext,
        room_id: str,
    ) -> bool:
        """Return whether the human requester could authorize this room's critical state themselves."""
        requester_id = context.requester_id
        config = context.current_config
        if requester_id == context.client.user_id or not is_human_requester_id(
            requester_id,
            config,
            context.runtime_paths,
        ):
            return False
        joined_ids = [
            user_id
            for user_id in sorted(equivalent_requester_ids(requester_id, config, context.runtime_paths))
            if await MatrixApiTools._is_joined(context.client, room_id, user_id)
        ]
        return await room_admin_power_user(context.client, room_id, joined_ids) is not None

    @staticmethod
    async def _is_joined(client: nio.AsyncClient, room_id: str, user_id: str) -> bool:
        membership = await client.room_get_state_event(room_id, "m.room.member", user_id)
        return (
            isinstance(membership, nio.RoomGetStateEventResponse)
            and isinstance(membership.content, dict)
            and membership.content.get("membership") == "join"
        )

    @classmethod
    async def _send_event_policy_error(
        cls,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str,
        content: dict[str, object],
    ) -> str | None:
        reserved_error = cls._reserved_event_type_error(
            action="send_event",
            room_id=room_id,
            event_type=event_type,
            plugin_namespaces=context.plugins.reserved_namespaces,
        )
        if reserved_error is not None:
            return reserved_error
        if event_type == "m.room.redaction":
            return cls._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=event_type,
                message="Event type 'm.room.redaction' must use redact instead of send_event.",
            )
        if event_type in cls._HARD_BLOCKED_STATE_TYPES:
            return cls._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=event_type,
                message=f"Event type '{event_type}' is blocked by matrix_api.",
            )
        if event_type in cls._DANGEROUS_STATE_TYPES:
            return cls._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=event_type,
                dangerous=True,
                message=(
                    f"Event type '{event_type}' is dangerous room state and cannot be sent with send_event. "
                    "Use put_state instead."
                ),
            )
        if not await cls._relation_targets_visible(context, room_id, content):
            return cls._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=event_type,
                message="A related event is unavailable.",
            )
        return None

    @staticmethod
    async def _relation_targets_visible(
        context: ToolRuntimeContext,
        room_id: str,
        content: dict[str, object],
    ) -> bool:
        relates_to = content.get("m.relates_to")
        if not isinstance(relates_to, dict):
            return True
        reply = relates_to.get("m.in_reply_to")
        targets = [relates_to.get("event_id"), reply.get("event_id") if isinstance(reply, dict) else None]
        if not any(isinstance(target, str) and target for target in targets):
            return True
        window = await read_room_history_window(context, room_id)
        for target in targets:
            if isinstance(target, str) and target and not await window.allows_event(target):
                return False
        return True

    async def _send_event(  # noqa: PLR0911
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str | None,
        content: dict[str, object] | None,
        dry_run: bool,
    ) -> str:
        normalized_event_type, event_type_error = self._validate_non_empty_string(
            event_type,
            field_name="event_type",
        )
        if event_type_error is not None:
            return self._error_payload(
                action="send_event",
                room_id=room_id,
                message=event_type_error,
            )
        normalized_content, content_error = self._validate_content(content, context.plugins.reserved_namespaces)
        if content_error is not None:
            return self._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=normalized_event_type,
                message=content_error,
            )

        assert normalized_event_type is not None
        assert normalized_content is not None

        if (
            policy_error := await self._send_event_policy_error(
                context,
                room_id=room_id,
                event_type=normalized_event_type,
                content=normalized_content,
            )
        ) is not None:
            return policy_error

        if not await event_thread_membership_known(
            context.conversation_reader,
            context.relations,
            room_id,
            event_type=normalized_event_type,
            content=normalized_content,
        ):
            return self._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=normalized_event_type,
                message="Failed to resolve threaded Matrix message send target.",
            )
        if dry_run:
            return self._payload(
                "ok",
                action="send_event",
                room_id=room_id,
                event_type=normalized_event_type,
                dry_run=True,
                would_send={
                    "event_type": normalized_event_type,
                    "content": normalized_content,
                },
            )

        if (limit_error := self._check_rate_limit(context, room_id, action="send_event")) is not None:
            return self._error_payload(
                action="send_event",
                room_id=room_id,
                event_type=normalized_event_type,
                message=limit_error,
            )

        acting_requester = None
        if normalized_event_type == "m.room.message" and is_access_checked_requester_id(
            context.requester_id,
            context.config,
            context.runtime_paths,
        ):
            acting_requester = context.requester_id
        try:
            response = await send_room_event_result(
                context.client,
                room_id,
                normalized_event_type,
                normalized_content,
                provenance=TurnOutput(context.turn_restrictions, acting_requester=acting_requester),
                operation="matrix_api_send_event",
            )
        except Exception as exc:
            response = exc

        if isinstance(response, nio.RoomSendResponse):
            self._audit_write(
                context=context,
                room_id=room_id,
                action="send_event",
                status="ok",
                event_type=normalized_event_type,
                content=normalized_content,
            )
            return self._payload(
                "ok",
                action="send_event",
                room_id=room_id,
                event_type=normalized_event_type,
                event_id=response.event_id,
            )

        self._audit_write(
            context=context,
            room_id=room_id,
            action="send_event",
            status="error",
            event_type=normalized_event_type,
            content=normalized_content,
            response=response,
        )
        return self._error_payload(
            action="send_event",
            room_id=room_id,
            event_type=normalized_event_type,
            message="Failed to send Matrix event.",
            response=response,
        )

    async def _get_history_scoped_state(
        self,
        context: ToolRuntimeContext,
        room_id: str,
        event_type: str,
        state_key: str,
    ) -> str:
        content = await read_history_scoped_state_content(context, room_id, event_type, state_key)
        fields = {"action": "get_state", "room_id": room_id, "event_type": event_type, "state_key": state_key}
        if content is not None and not isinstance(content, dict):
            return self._error_payload(**fields, message="Failed to fetch Matrix state event.", response=content)
        return self._payload(
            "ok",
            **fields,
            found=content is not None,
            **({"content": content} if content is not None else {}),
        )

    async def _get_state(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str | None,
        state_key: str | None,
    ) -> str:
        normalized_event_type, event_type_error = self._validate_non_empty_string(
            event_type,
            field_name="event_type",
        )
        if event_type_error is not None:
            return self._error_payload(
                action="get_state",
                room_id=room_id,
                message=event_type_error,
            )
        resolved_state_key = state_key or ""

        assert normalized_event_type is not None
        if normalized_event_type in HISTORY_SCOPED_STATE_TYPES:
            return await self._get_history_scoped_state(
                context,
                room_id,
                normalized_event_type,
                resolved_state_key,
            )

        try:
            response = await context.client.room_get_state_event(
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
            )
        except Exception as exc:
            response = exc

        if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
            return self._payload(
                "ok",
                action="get_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                found=False,
            )
        if isinstance(response, nio.RoomGetStateEventResponse):
            if not isinstance(response.content, dict):
                return self._error_payload(
                    action="get_state",
                    room_id=room_id,
                    event_type=normalized_event_type,
                    state_key=resolved_state_key,
                    message="Matrix returned malformed state content.",
                    response=response,
                )
            return self._payload(
                "ok",
                action="get_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                found=True,
                content=response.content,
            )
        return self._error_payload(
            action="get_state",
            room_id=room_id,
            event_type=normalized_event_type,
            state_key=resolved_state_key,
            message="Failed to fetch Matrix state event.",
            response=response,
        )

    async def _put_state(  # noqa: PLR0911
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_type: str | None,
        state_key: str | None,
        content: dict[str, object] | None,
        dry_run: bool,
        allow_dangerous: bool,
    ) -> str:
        normalized_event_type, event_type_error = self._validate_non_empty_string(
            event_type,
            field_name="event_type",
        )
        if event_type_error is not None:
            return self._error_payload(
                action="put_state",
                room_id=room_id,
                message=event_type_error,
            )
        resolved_state_key = state_key or ""
        normalized_content, content_error = self._validate_content(content, context.plugins.reserved_namespaces)
        if content_error is not None:
            return self._error_payload(
                action="put_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                message=content_error,
            )

        assert normalized_event_type is not None
        assert normalized_content is not None

        if normalized_event_type == "m.room.message":
            return self._error_payload(
                action="put_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                message="m.room.message is a timeline event. Use send_event or matrix_message instead of put_state.",
            )

        policy_error, dangerous = await self._state_write_policy_error(
            context,
            action="put_state",
            room_id=room_id,
            event_type=normalized_event_type,
            state_key=resolved_state_key,
            allow_dangerous=allow_dangerous,
        )
        if policy_error is not None:
            return policy_error

        if dry_run:
            return self._payload(
                "ok",
                action="put_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                dry_run=True,
                dangerous=dangerous,
                would_put={
                    "event_type": normalized_event_type,
                    "state_key": resolved_state_key,
                    "content": normalized_content,
                },
            )

        if (limit_error := self._check_rate_limit(context, room_id, action="put_state")) is not None:
            return self._error_payload(
                action="put_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                message=limit_error,
            )

        try:
            response = await context.client.room_put_state(
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                content=normalized_content,
            )
        except Exception as exc:
            response = exc

        if isinstance(response, nio.RoomPutStateResponse):
            self._audit_write(
                context=context,
                room_id=room_id,
                action="put_state",
                status="ok",
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                dangerous=dangerous,
                content=normalized_content,
            )
            return self._payload(
                "ok",
                action="put_state",
                room_id=room_id,
                event_type=normalized_event_type,
                state_key=resolved_state_key,
                event_id=response.event_id,
            )

        self._audit_write(
            context=context,
            room_id=room_id,
            action="put_state",
            status="error",
            event_type=normalized_event_type,
            state_key=resolved_state_key,
            dangerous=dangerous,
            content=normalized_content,
            response=response,
        )
        return self._error_payload(
            action="put_state",
            room_id=room_id,
            event_type=normalized_event_type,
            state_key=resolved_state_key,
            message="Failed to write Matrix state event.",
            response=response,
        )

    async def _redaction_state_policy_error(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_id: str,
        allow_dangerous: bool,
    ) -> tuple[str | None, bool]:
        """Hold a state event redaction to the put_state policy, because redacting current state rewrites it."""
        try:
            response = await context.client.room_get_event(room_id, event_id)
        except Exception as exc:
            response = exc
        if not isinstance(response, nio.RoomGetEventResponse):
            details = (
                None
                if isinstance(response, nio.RoomGetEventError)
                and response.status_code in {"M_NOT_FOUND", "M_FORBIDDEN"}
                else response
            )
            return (
                self._error_payload(
                    action="redact",
                    room_id=room_id,
                    target_event_id=event_id,
                    message="Failed to fetch the redaction target.",
                    response=details,
                ),
                False,
            )
        target = response.event.source
        window = await read_room_history_window(context, room_id)
        if not isinstance(target, dict) or not await window.allows_raw_event(target):
            return self._error_payload(
                action="redact",
                room_id=room_id,
                target_event_id=event_id,
                message="Failed to fetch the redaction target.",
            ), False
        if "state_key" not in target:
            return None, False
        return await self._state_write_policy_error(
            context,
            action="redact",
            room_id=room_id,
            event_type=str(target["type"]),
            state_key=str(target["state_key"]),
            allow_dangerous=allow_dangerous,
        )

    async def _redact(  # noqa: PLR0911
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_id: str | None,
        reason: str | None,
        dry_run: bool,
        allow_dangerous: bool,
    ) -> str:
        normalized_event_id, event_id_error = self._validate_non_empty_string(
            event_id,
            field_name="event_id",
        )
        normalized_reason = (reason or "").strip() or None
        if event_id_error is not None:
            return self._error_payload(
                action="redact",
                room_id=room_id,
                message=event_id_error,
            )

        assert normalized_event_id is not None

        # Do not classify hidden targets: the classification error would distinguish them from missing events.
        state_policy_error, dangerous = await self._redaction_state_policy_error(
            context,
            room_id=room_id,
            event_id=normalized_event_id,
            allow_dangerous=allow_dangerous,
        )
        if state_policy_error is not None:
            return state_policy_error

        # A redaction whose thread membership is unknown fails closed.
        if not await redaction_thread_membership_known(
            context.conversation_reader,
            context.relations,
            room_id,
            event_id=normalized_event_id,
        ):
            return self._error_payload(
                action="redact",
                room_id=room_id,
                target_event_id=normalized_event_id,
                message="Failed to resolve redaction target thread mapping.",
            )
        if dry_run:
            return self._payload(
                "ok",
                action="redact",
                room_id=room_id,
                target_event_id=normalized_event_id,
                reason=normalized_reason,
                dry_run=True,
                would_redact={
                    "event_id": normalized_event_id,
                    "reason": normalized_reason,
                },
            )

        if (limit_error := self._check_rate_limit(context, room_id, action="redact")) is not None:
            return self._error_payload(
                action="redact",
                room_id=room_id,
                target_event_id=normalized_event_id,
                message=limit_error,
            )

        try:
            response = await context.client.room_redact(
                room_id=room_id,
                event_id=normalized_event_id,
                reason=normalized_reason,
            )
        except Exception as exc:
            response = exc

        if isinstance(response, nio.RoomRedactResponse):
            self._audit_write(
                context=context,
                room_id=room_id,
                action="redact",
                status="ok",
                target_event_id=normalized_event_id,
                reason=normalized_reason,
                dangerous=dangerous,
            )
            return self._payload(
                "ok",
                action="redact",
                room_id=room_id,
                target_event_id=normalized_event_id,
                reason=normalized_reason,
                redaction_event_id=response.event_id,
            )

        self._audit_write(
            context=context,
            room_id=room_id,
            action="redact",
            status="error",
            target_event_id=normalized_event_id,
            reason=normalized_reason,
            dangerous=dangerous,
            response=response,
        )
        return self._error_payload(
            action="redact",
            room_id=room_id,
            target_event_id=normalized_event_id,
            message="Failed to redact Matrix event.",
            response=response,
        )

    async def _get_event(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        event_id: str | None,
    ) -> str:
        normalized_event_id, event_id_error = self._validate_non_empty_string(
            event_id,
            field_name="event_id",
        )
        if event_id_error is not None:
            return self._error_payload(
                action="get_event",
                room_id=room_id,
                message=event_id_error,
            )

        assert normalized_event_id is not None

        try:
            response = await context.client.room_get_event(room_id, normalized_event_id)
        except Exception as exc:
            response = exc

        missing = self._payload("ok", action="get_event", room_id=room_id, event_id=normalized_event_id, found=False)
        if isinstance(response, nio.RoomGetEventError) and response.status_code in {"M_NOT_FOUND", "M_FORBIDDEN"}:
            return missing
        if isinstance(response, nio.RoomGetEventResponse):
            raw_event = response.event.source
            window = await read_room_history_window(context, room_id)
            if not isinstance(raw_event, dict) or not await window.allows_raw_event(raw_event):
                return missing
            event_data = (
                {**raw_event, "content": stripped}
                if isinstance(raw_content := raw_event.get("content"), dict)
                and (stripped := strip_inline_media_from_content(raw_content)) is not raw_content
                else raw_event
            )
            payload: dict[str, object] = {
                "action": "get_event",
                "room_id": room_id,
                "event_id": normalized_event_id,
                "found": True,
                "event": await window.sanitize_event(event_data),
            }
            if "type" in raw_event:
                payload["event_type"] = raw_event["type"]
            if "sender" in raw_event:
                payload["sender"] = raw_event["sender"]
            if "origin_server_ts" in raw_event:
                payload["origin_server_ts"] = raw_event["origin_server_ts"]
            return self._payload("ok", **payload)
        return self._error_payload(
            action="get_event",
            room_id=room_id,
            event_id=normalized_event_id,
            message="Failed to fetch Matrix event.",
            response=response,
        )

    async def _visible_search_results(
        self,
        response: _MatrixSearchResponse,
        window: RoomReadHistoryWindow,
        *,
        room_id: str,
        include_context: bool,
    ) -> list[dict[str, object]]:
        results = []
        for raw_result in response.results:
            raw_event = raw_result.get("result")
            if (
                not isinstance(raw_event, dict)
                or raw_event.get("room_id") != room_id
                or not await window.allows_raw_event(raw_event)
            ):
                continue
            event = self._normalize_search_event_payload(raw_event)
            rank = raw_result.get("rank")
            result: dict[str, object] = {"rank": float(rank) if isinstance(rank, (int, float)) else 0.0, **event}
            if include_context:
                context = await self._normalize_search_context_payload(
                    raw_result.get("context"),
                    window,
                    event["sender"],
                    room_id=room_id,
                )
                if context is not None:
                    result["context"] = context
            results.append(result)
        return results

    async def _search(
        self,
        context: ToolRuntimeContext,
        *,
        room_id: str,
        search_term: str | None,
        keys: Sequence[str] | None,
        order_by: str | None,
        limit: int | None,
        next_batch: str | None,
        search_filter: dict[str, object] | None,
        event_context: dict[str, object] | None,
    ) -> str:
        requested_limit = 10 if limit is None else limit
        server_limit = requested_limit
        try:
            request_body = self._build_search_request_body(
                room_id=room_id,
                search_term=search_term,
                keys=keys,
                order_by="rank" if order_by is None else order_by,
                limit=requested_limit,
                search_filter=search_filter,
                event_context=event_context,
            )
            path = self._build_search_path(next_batch)
        except ValueError as exc:
            return self._error_payload(
                action="search",
                room_id=room_id,
                message=str(exc),
            )

        window = await read_room_history_window(context, room_id)
        room_events = request_body["search_categories"]["room_events"]
        resolved_order_by = room_events["order_by"]
        filter_payload = room_events["filter"]
        assert isinstance(filter_payload, dict)
        not_rooms = filter_payload.get("not_rooms", [])
        retry_ranked = next_batch is None and resolved_order_by == "rank"
        excluded_rooms = {room for room in not_rooms if isinstance(room, str)} if isinstance(not_rooms, list) else set()
        seen_foreign_rooms: set[str] = set()
        request_json = nio.Api.to_json(request_body)
        visible_results: list[dict[str, object]] = []
        current_batch = next_batch.strip() if next_batch is not None else None
        seen_batches = {current_batch}
        out_next_batch = None
        for page in range(MAX_FILTERED_THREADS_PAGES):
            try:
                response = await context.client._send(_MatrixSearchResponse, "POST", path, request_json)
            except Exception as exc:
                response = exc
            if not isinstance(response, _MatrixSearchResponse):
                return self._error_payload(
                    action="search",
                    room_id=room_id,
                    message="Failed to search Matrix room events.",
                    response=response,
                )
            page_visible = await self._visible_search_results(
                response,
                window,
                room_id=room_id,
                include_context=event_context is not None,
            )
            if (
                page == 0
                and window.is_unrestricted
                and not window.has_predecessor
                and len(page_visible) == len(response.results)
            ):
                return self._payload(
                    "ok",
                    action="search",
                    room_id=room_id,
                    count=response.count,
                    next_batch=response.next_batch,
                    results=page_visible[:requested_limit],
                )
            seen_foreign_rooms.update(
                foreign
                for hit in (response.results if retry_ranked else ())
                if isinstance(event := hit.get("result"), dict)
                and isinstance(foreign := event.get("room_id"), str)
                and foreign != room_id
            )
            if page_visible and visible_results and len(visible_results) + len(page_visible) > requested_limit:
                # Replay this whole visible page on the next call instead of losing its overflow.
                out_next_batch = current_batch
                break
            visible_results.extend(page_visible[:requested_limit])
            current_batch = response.next_batch.strip() if response.next_batch is not None else None
            if len(visible_results) >= requested_limit or page + 1 == MAX_FILTERED_THREADS_PAGES:
                out_next_batch = current_batch if current_batch and current_batch not in seen_batches else None
                break
            if not current_batch or current_batch in seen_batches:
                replay_limit = (
                    _prepare_ranked_search_replay(
                        filter_payload,
                        server_limit=server_limit,
                        response_size=len(response.results),
                        seen_foreign_rooms=seen_foreign_rooms,
                        excluded_rooms=excluded_rooms,
                    )
                    if retry_ranked
                    else None
                )
                if replay_limit is None:
                    break
                server_limit = replay_limit
                request_json = nio.Api.to_json(request_body)
                visible_results = []
                current_batch = None
                seen_batches = {None}
                path = self._build_search_path(None)
                continue
            seen_batches.add(current_batch)
            path = self._build_search_path(current_batch)

        return self._payload(
            "ok",
            action="search",
            room_id=room_id,
            count=len(visible_results),
            next_batch=out_next_batch,
            results=visible_results,
        )

    async def _prepare_action(
        self,
        function_name: str,
        action: object,
        allowed_by_action: dict[str, frozenset[str]],
        sibling: tuple[str, dict[str, frozenset[str]]],
        params: dict[str, object],
        room_id: str | None,
    ) -> tuple[ToolRuntimeContext, str, str] | str:
        if isinstance(context := tool_context_or_error(self._payload, "Matrix API"), str):
            return context

        normalized_action = action.strip().lower() if isinstance(action, str) else action
        if (
            error := validate_action_params(
                function_name,
                normalized_action,
                allowed_by_action,
                params,
                sibling=sibling,
            )
        ) is not None:
            action_label = (
                normalized_action if isinstance(normalized_action, str) and normalized_action else str(action)
            )
            return self._error_payload(action=action_label, message=error)
        assert isinstance(normalized_action, str)

        resolved_room_id, room_id_error = self._resolve_room_id(context, room_id)
        if room_id_error is not None:
            return self._error_payload(action=normalized_action, room_id=resolved_room_id, message=room_id_error)

        if not await room_access_allowed(context, resolved_room_id):
            return self._error_payload(
                action=normalized_action,
                room_id=resolved_room_id,
                message="Not authorized to access the target room.",
            )
        return context, normalized_action, resolved_room_id

    @tool(offer_background_after=False, offer_output_path=True, read_only=True)
    async def matrix_api_read(
        self,
        action: Literal["get_state", "get_event", "search"],
        room_id: str | None = None,
        event_type: str | None = None,
        state_key: str | None = None,
        event_id: str | None = None,
        search_term: str | None = None,
        keys: list[_SearchKey] | None = None,
        order_by: Literal["rank", "recent"] | None = None,
        limit: int | None = None,
        next_batch: str | None = None,
        filter: dict[str, object] | None = None,  # noqa: A002
        event_context: dict[str, object] | None = None,
    ) -> str:
        """Read-only low-level Matrix API (`room_id` defaults to current room; pass only parameters for the chosen action).

        Actions:
        - `get_state`: Read state event (`event_type`, optional `state_key`).
        - `get_event`: Fetch raw event by `event_id` (v3 replies store calls only in `io.mindroom.tool_trace.events`).
        - `search`: Single-room full-text search (`search_term`, optional `keys`, `order_by` default `'rank'`, `limit` 1-50 default 10, `next_batch`, `filter`, `event_context`). Results return snippets; use `get_event` for full content. `filter.rooms` must match `room_id`; `filter.limit` is rejected.
        """
        params: dict[str, object] = {key: value for key, value in locals().items() if key not in {"self", "action"}}
        prepared = await self._prepare_action(
            "matrix_api_read",
            action,
            self._READ_ALLOWED,
            ("matrix_api_write", self._WRITE_ALLOWED),
            params,
            room_id,
        )
        if isinstance(prepared, str):
            return prepared
        context, normalized_action, resolved_room_id = prepared

        if normalized_action == "get_state":
            return await self._get_state(
                context,
                room_id=resolved_room_id,
                event_type=event_type,
                state_key=state_key,
            )
        if normalized_action == "get_event":
            return await self._get_event(
                context,
                room_id=resolved_room_id,
                event_id=event_id,
            )
        return await self._search(
            context,
            room_id=resolved_room_id,
            search_term=search_term,
            keys=keys,
            order_by=order_by,
            limit=limit,
            next_batch=next_batch,
            search_filter=filter,
            event_context=event_context,
        )

    @tool(offer_background_after=False, offer_output_path=False)
    async def matrix_api_write(
        self,
        action: Literal["send_event", "put_state", "redact"],
        room_id: str | None = None,
        event_type: str | None = None,
        content: dict[str, object] | None = None,
        state_key: str | None = None,
        event_id: str | None = None,
        reason: str | None = None,
        dry_run: bool = False,
        allow_dangerous: bool | None = None,
    ) -> str:
        """Mutating low-level Matrix API (`room_id` defaults to current room; all actions accept optional `dry_run`; pass only parameters for the chosen action).

        Actions:
        - `send_event`: Send room event (`event_type`, `content`).
        - `put_state`: Write state event (`event_type`, `content`, optional `state_key`, `allow_dangerous`).
        - `redact`: Redact `event_id` (optional `reason`, `allow_dangerous`; state redaction follows `put_state` policy).

        Rules: `com.mindroom.*`, `io.mindroom.*`, and `chat.mindroom.*` are reserved (blocked in `content` keys and written event types). `allow_dangerous` unlocks high-risk state types for `put_state`/`redact` (requires joined room admin).
        """
        params: dict[str, object] = {key: value for key, value in locals().items() if key not in {"self", "action"}}
        prepared = await self._prepare_action(
            "matrix_api_write",
            action,
            self._WRITE_ALLOWED,
            ("matrix_api_read", self._READ_ALLOWED),
            params,
            room_id,
        )
        if isinstance(prepared, str):
            return prepared
        context, normalized_action, resolved_room_id = prepared

        resolved_allow_dangerous = False if allow_dangerous is None else allow_dangerous
        if normalized_action == "send_event":
            return await self._send_event(
                context,
                room_id=resolved_room_id,
                event_type=event_type,
                content=content,
                dry_run=dry_run,
            )
        if normalized_action == "put_state":
            return await self._put_state(
                context,
                room_id=resolved_room_id,
                event_type=event_type,
                state_key=state_key,
                content=content,
                dry_run=dry_run,
                allow_dangerous=resolved_allow_dangerous,
            )
        return await self._redact(
            context,
            room_id=resolved_room_id,
            event_id=event_id,
            reason=reason,
            dry_run=dry_run,
            allow_dangerous=resolved_allow_dangerous,
        )
