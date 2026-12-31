"""Private, room-scoped command discovery over authenticated Matrix Olm."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import nio

from mindroom.authorization import responder_candidate_entities_from_cached_room
from mindroom.logging_config import get_logger
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.olm_to_device import (
    ToDeviceAdmission,
    ToDeviceDroppedError,
    ToDevicePhaseTiming,
    authenticated_sender_matches,
    pinned_authenticated_sender,
    register_admitted_to_device_callback,
    send_encrypted_to_device,
)
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.olm_to_device import ToDeviceCallbackWrapper

__all__ = ["register_command_catalog_receiver"]

_REQUEST_TYPE = "io.mindroom.commands.request"
_RESPONSE_TYPE = "io.mindroom.commands.response"
_DEADLINE_SECONDS = 12.0
_MAX_IN_FLIGHT = 8
_MAX_USER_IN_FLIGHT = 4
_MAX_USER_REQUESTS = 8  # Per sender, in a rolling _DEADLINE_SECONDS window.
_MAX_RATE_USERS = 1024
_MAX_COMMANDS = 256
_MAX_RESPONSE_BYTES = 64 * 1024
logger = get_logger("mindroom.command_catalog_receiver")


@dataclass(frozen=True, slots=True)
class _Request:
    request_id: str
    room_id: str


def _parse(event: object) -> _Request | None:
    if not isinstance(event, nio.AuthenticatedToDeviceEvent) or event.type != _REQUEST_TYPE:
        return None
    raw = event.source.get("content")
    if not isinstance(raw, Mapping) or set(raw) != {"version", "request_id", "room_id"}:
        return None
    raw = cast("Mapping[str, object]", raw)
    if type(raw["version"]) is not int or raw["version"] != 1:
        return None
    request_id, room_id = raw["request_id"], raw["room_id"]
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
        return None
    if not isinstance(room_id, str) or not room_id.strip() or len(room_id) > 1024:
        return None
    return _Request(request_id, room_id)


def _drop(
    event: nio.AuthenticatedToDeviceEvent,
    request: _Request,
    reason: str,
    *,
    timing: dict[str, object] | None = None,
) -> bool:
    logger.info(
        "command_catalog_dropped",
        reason=reason,
        sender=event.sender,
        room_id=request.room_id,
        request_id=request.request_id,
        **(timing or {}),
    )
    return False


class _Receiver:
    def __init__(
        self,
        *,
        client: nio.AsyncClient,
        runtime_paths: RuntimePaths,
        config_getter: Callable[[], Config],
        membership_index: AgentReplyMembershipIndex,
        answers_in_room: Callable[[str], bool],
    ) -> None:
        self.client = client
        self.paths = runtime_paths
        self.config_getter = config_getter
        self.membership_index = membership_index
        self.answers_in_room = answers_in_room
        self.admission = ToDeviceAdmission[_Request](
            window_seconds=_DEADLINE_SECONDS,
            max_in_flight=_MAX_IN_FLIGHT,
            max_user_in_flight=_MAX_USER_IN_FLIGHT,
            max_user_requests=_MAX_USER_REQUESTS,
            max_rate_users=_MAX_RATE_USERS,
            suppress_expired_duplicates=True,
        )

    def admit(self, event: nio.AuthenticatedToDeviceEvent) -> bool:
        """Reserve bounded work before spawning an asynchronous callback."""
        request = _parse(event)
        if request is None:
            return False
        if not self.answers_in_room(request.room_id):
            return _drop(event, request, "not_room_poster")
        if (target := pinned_authenticated_sender(self.client, event, PinnedMatrixDevice)) is None:
            return _drop(event, request, "unknown_sender_device")
        key = (event.sender, event.authenticated_sender.device_id, request)
        reason = self.admission.reserve(key, target)
        if reason in {"rate_limited_global_users", "rate_limited_user_window"}:
            reason = "rate_limited_window"
        return True if reason is None else _drop(event, request, reason)

    async def _respond(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        request: _Request,
        target: PinnedMatrixDevice,
        timing: ToDevicePhaseTiming,
    ) -> None:
        timing.enter("scope")
        if not authenticated_sender_matches(self.client, event, target):
            raise ToDeviceDroppedError(reason="sender_device_changed")
        config = self.config_getter()
        after = await read_joined_room(self.client, request.room_id, plain=True)
        if after is None or not {event.sender, self.client.user_id}.issubset(after.users):
            raise ToDeviceDroppedError(reason="not_joined")
        candidates = responder_candidate_entities_from_cached_room(
            after,
            event.sender,
            config,
            self.paths,
            self.membership_index,
        )
        if not any(candidate.full_id in after.users for candidate in candidates):
            raise ToDeviceDroppedError(reason="no_addressable_entity")

        timing.enter("preparation")
        registry = config_plugins(config, self.paths).commands
        commands = registry.catalog_entries()
        if len(commands) > _MAX_COMMANDS:
            raise ToDeviceDroppedError(reason="too_many_commands")
        content: dict[str, object] = {
            "version": 1,
            "request_id": request.request_id,
            "room_id": request.room_id,
            "revision": registry.catalog_revision(commands),
            "commands": list(commands),
        }
        # Match the transport's default JSON representation, including escapes.
        if len(json.dumps(content).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ToDeviceDroppedError(reason="response_too_large")

        timing.enter("revalidation")
        # No await since the authoritative member read. Recheck live config, poster and device at NIO handoff.
        if self.config_getter() is not config or not self.answers_in_room(request.room_id):
            raise ToDeviceDroppedError(reason="room_scope_changed")
        if not authenticated_sender_matches(self.client, event, target):
            raise ToDeviceDroppedError(reason="sender_device_changed")
        timing.enter("encrypted_send")
        await send_encrypted_to_device(self.client, target, event_type=_RESPONSE_TYPE, content=content, volatile=True)

    async def on_event(self, event: nio.AuthenticatedToDeviceEvent) -> None:
        if (request := _parse(event)) is None:
            return
        timing = ToDevicePhaseTiming()
        await self.admission.run_admitted(
            (event.sender, event.authenticated_sender.device_id, request),
            lambda target: self._respond(event, request, target, timing),
            on_drop=lambda reason, _received: _drop(event, request, reason),
            on_timeout=lambda received: _drop(event, request, "timeout", timing=timing.timeout_fields(received)),
            on_error=lambda exc, _received: logger.warning(
                "command_catalog_failed",
                sender=event.sender,
                error_type=type(exc).__name__,
            ),
        )


def register_command_catalog_receiver(
    *,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    config_getter: Callable[[], Config],
    membership_index: AgentReplyMembershipIndex,
    answers_in_room: Callable[[str], bool],
    callback_wrapper: ToDeviceCallbackWrapper,
) -> None:
    """Accept encrypted command discovery only on the elected poster of the requested room."""
    receiver = _Receiver(
        client=client,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        membership_index=membership_index,
        answers_in_room=answers_in_room,
    )
    register_admitted_to_device_callback(
        client,
        admit=receiver.admit,
        on_event=receiver.on_event,
        callback_wrapper=callback_wrapper,
    )
