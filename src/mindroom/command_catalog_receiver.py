"""Private, room-scoped command discovery over authenticated Matrix Olm."""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import nio

from mindroom.authorization import responder_candidate_entities_from_cached_room
from mindroom.logging_config import get_logger
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.olm_to_device import (
    authenticated_sender_is_current,
    authenticated_sender_matches,
    send_encrypted_to_device,
)
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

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
logger = get_logger(__name__)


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


class _DroppedError(Exception):
    """Discovery declines without returning catalog content or errors to the client."""

    def __init__(self, *, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _drop(event: nio.AuthenticatedToDeviceEvent, request: _Request, reason: str) -> bool:
    logger.info(
        "command_catalog_dropped",
        reason=reason,
        sender=event.sender,
        room_id=request.room_id,
        request_id=request.request_id,
    )
    return False


type _Key = tuple[str, str, _Request]


def _key(event: nio.AuthenticatedToDeviceEvent, request: _Request) -> _Key:
    return event.sender, event.authenticated_sender.device_id, request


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
        self.active: dict[_Key, tuple[float, PinnedMatrixDevice]] = {}
        self.rates: OrderedDict[str, list[float]] = OrderedDict()

    def admit(self, event: nio.AuthenticatedToDeviceEvent) -> bool:  # noqa: PLR0911
        """Reserve bounded work before spawning an asynchronous callback."""
        request = _parse(event)
        if request is None:
            return False
        if not self.answers_in_room(request.room_id):
            return _drop(event, request, "not_room_poster")
        if not authenticated_sender_is_current(self.client, event):
            return _drop(event, request, "unknown_sender_device")
        key = _key(event, request)
        if key in self.active:
            return _drop(event, request, "duplicate_in_flight")
        if len(self.active) >= _MAX_IN_FLIGHT:
            return _drop(event, request, "rate_limited_global")
        if sum(user_id == event.sender for user_id, _, _ in self.active) >= _MAX_USER_IN_FLIGHT:
            return _drop(event, request, "rate_limited_user_inflight")
        now = time.monotonic()
        if not self._take_rate_slot(event.sender, now):
            return _drop(event, request, "rate_limited_window")
        device = event.authenticated_sender
        self.active[key] = (
            now + _DEADLINE_SECONDS,
            PinnedMatrixDevice(device.user_id, device.device_id, device.ed25519),
        )
        return True

    def _take_rate_slot(self, user_id: str, now: float) -> bool:
        cutoff = now - _DEADLINE_SECONDS
        while self.rates and next(iter(self.rates.values()))[-1] <= cutoff:
            self.rates.popitem(last=False)
        if user_id not in self.rates and len(self.rates) >= _MAX_RATE_USERS:
            return False
        recent = [stamp for stamp in self.rates.get(user_id, []) if stamp > cutoff]
        if len(recent) >= _MAX_USER_REQUESTS:
            return False
        self.rates[user_id] = [*recent, now]
        self.rates.move_to_end(user_id)
        return True

    async def _respond(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        request: _Request,
        target: PinnedMatrixDevice,
    ) -> None:
        if not authenticated_sender_matches(self.client, event, target):
            raise _DroppedError(reason="sender_device_changed")
        config = self.config_getter()
        after = await read_joined_room(self.client, request.room_id)
        if after is None or not {event.sender, self.client.user_id}.issubset(after.users):
            raise _DroppedError(reason="not_joined")
        candidates = responder_candidate_entities_from_cached_room(
            after,
            event.sender,
            config,
            self.paths,
            self.membership_index,
        )
        if not any(candidate.full_id in after.users for candidate in candidates):
            raise _DroppedError(reason="no_addressable_entity")

        registry = config_plugins(config, self.paths).commands
        commands = registry.catalog_entries()
        if len(commands) > _MAX_COMMANDS:
            raise _DroppedError(reason="too_many_commands")
        content: dict[str, object] = {
            "version": 1,
            "request_id": request.request_id,
            "room_id": request.room_id,
            "revision": registry.catalog_revision(),
            "commands": list(commands),
        }
        # Match the transport's default JSON representation, including escapes.
        if len(json.dumps(content).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise _DroppedError(reason="response_too_large")

        # No await since the authoritative member read. Recheck live config, poster and device at NIO handoff.
        if self.config_getter() is not config or not self.answers_in_room(request.room_id):
            raise _DroppedError(reason="room_scope_changed")
        if not authenticated_sender_matches(self.client, event, target):
            raise _DroppedError(reason="sender_device_changed")
        await send_encrypted_to_device(self.client, target, event_type=_RESPONSE_TYPE, content=content)

    async def on_event(self, event: nio.AuthenticatedToDeviceEvent) -> None:
        request = _parse(event)
        if request is None:
            return
        key = _key(event, request)
        admitted = self.active.get(key)
        if admitted is None:
            return
        deadline, target = admitted
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                _drop(event, request, "timeout")
                return
            async with asyncio.timeout(remaining):
                await self._respond(event, request, target)
        except _DroppedError as exc:
            _drop(event, request, exc.reason)
        except TimeoutError:
            _drop(event, request, "timeout")
        except asyncio.CancelledError:
            _drop(event, request, "cancelled")
            raise
        except Exception as exc:
            logger.warning("command_catalog_failed", sender=event.sender, error_type=type(exc).__name__)
        finally:
            self.active.pop(key, None)


def register_command_catalog_receiver(
    *,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    config_getter: Callable[[], Config],
    membership_index: AgentReplyMembershipIndex,
    answers_in_room: Callable[[str], bool],
    callback_wrapper: Callable[
        [Callable[[nio.AuthenticatedToDeviceEvent], Awaitable[None]]],
        Callable[..., Awaitable[None]],
    ],
) -> None:
    """Accept encrypted command discovery only on the elected poster of the requested room."""
    receiver = _Receiver(
        client=client,
        runtime_paths=runtime_paths,
        config_getter=config_getter,
        membership_index=membership_index,
        answers_in_room=answers_in_room,
    )
    wrapped = callback_wrapper(receiver.on_event)

    async def on_event(event: nio.AuthenticatedToDeviceEvent) -> None:
        if receiver.admit(event):
            await wrapped(event)

    client.add_to_device_callback(on_event, nio.AuthenticatedToDeviceEvent)
