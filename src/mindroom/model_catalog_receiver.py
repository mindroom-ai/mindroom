"""Owner-account authenticated, bounded Matrix model discovery lifecycle."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeIs, cast

import nio

from mindroom.config.models import split_model_reference
from mindroom.logging_config import get_logger
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import (
    ToDeviceAdmission,
    ToDeviceDroppedError,
    ToDevicePhaseTiming,
    authenticated_sender_matches,
    pinned_authenticated_sender,
    register_admitted_to_device_callback,
    send_encrypted_to_device,
)
from mindroom.matrix.room_membership import room_membership_snapshot
from mindroom.model_catalog import ModelCatalog
from mindroom.model_selection_scope import model_picker_thread_root_denial, validate_model_picker_scope
from mindroom.thread_models import resolve_thread_model_override
from mindroom.turn_model import resolve_inherited_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.olm_to_device import ToDeviceCallbackWrapper
    from mindroom.model_catalog import ModelCatalogEntry
    from mindroom.model_selection_scope import ModelPickerScope

__all__ = ["register_model_catalog_receiver"]

_REQUEST_TYPE = "io.mindroom.models.request"
_RESPONSE_TYPE = "io.mindroom.models.response"
_DEADLINE_SECONDS = 12.0
_MAX_IN_FLIGHT = 8
_MAX_USER_IN_FLIGHT = 4
_MAX_USER_REQUESTS = 8
_MAX_RATE_USERS = 1024
_MAX_MODELS = 256
_MAX_RESPONSE_BYTES = 64 * 1024
logger = get_logger(__name__)


@dataclass(frozen=True)
class _Request:
    request_id: str
    room_id: str
    thread_id: str | None


def _is_request(event: object) -> TypeIs[nio.AuthenticatedToDeviceEvent]:
    return isinstance(event, nio.AuthenticatedToDeviceEvent) and event.type == _REQUEST_TYPE


def _log_context(
    event: nio.AuthenticatedToDeviceEvent,
    request: _Request | None,
    received: float | None = None,
) -> dict[str, object]:
    """Identify a request without its content, for diagnosing pickers that never appear."""
    context: dict[str, object] = {
        "sender": event.sender,
        "sender_device_id": event.authenticated_sender.device_id,
    }
    if request is not None:
        context |= {"request_id": request.request_id, "room_id": request.room_id, "thread_id": request.thread_id}
    if received is not None:
        context["elapsed_ms"] = round((time.monotonic() - received) * 1000)
    return context


def _parse(event: object) -> _Request | None:
    if not _is_request(event):
        return None
    raw = event.source.get("content")
    if not isinstance(raw, Mapping):
        return None
    raw = cast("Mapping[str, object]", raw)
    if set(raw) not in ({"version", "request_id", "room_id"}, {"version", "request_id", "room_id", "thread_id"}):
        return None
    if type(raw["version"]) is not int or raw["version"] != 1:
        return None
    for key, limit in (("request_id", 128), ("room_id", 1024), ("thread_id", 1024)):
        if key == "thread_id" and key not in raw:
            continue
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            return None
    return _Request(
        cast("str", raw["request_id"]),
        cast("str", raw["room_id"]),
        cast("str | None", raw.get("thread_id")),
    )


def _model_choice(field: str, reference: str | None) -> dict[str, object]:
    """Report a model reference as its catalog key in ``field``, with its level as ``reasoning`` when it names one."""
    if reference is None:
        return {field: None}
    model_name, level = split_model_reference(reference)
    return {field: model_name} if level is None else {field: model_name, "reasoning": level}


def _drop(
    event: nio.AuthenticatedToDeviceEvent,
    request: _Request | None,
    reason: str,
    received: float | None = None,
    *,
    timing: dict[str, object] | None = None,
) -> bool:
    """Log one silently dropped request; the client sees only a missing reply."""
    logger.info("model_catalog_dropped", reason=reason, **_log_context(event, request, received), **(timing or {}))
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
        self.answers_in_room = answers_in_room
        self.client = client
        self.paths = runtime_paths
        self.config_getter = config_getter
        self.membership_index = membership_index
        self.catalog = ModelCatalog(client=client, runtime_paths=runtime_paths)
        self.admission = ToDeviceAdmission[_Request](
            window_seconds=_DEADLINE_SECONDS,
            max_in_flight=_MAX_IN_FLIGHT,
            max_user_in_flight=_MAX_USER_IN_FLIGHT,
            max_user_requests=_MAX_USER_REQUESTS,
            max_rate_users=_MAX_RATE_USERS,
            suppress_expired_duplicates=True,
        )

    def admit(self, event: nio.AuthenticatedToDeviceEvent) -> bool:
        """Reserve bounded work synchronously, before the task wrapper queues it."""
        if not _is_request(event):
            return False
        request = _parse(event)
        if request is None:
            return _drop(event, None, "unparseable")
        # One device answers per room, so a client sees one runtime there.
        if not self.answers_in_room(request.room_id):
            return _drop(event, request, "not_room_poster")
        if (target := pinned_authenticated_sender(self.client, event, PinnedMatrixDevice)) is None:
            return _drop(event, request, "unknown_sender_device")
        key = (event.sender, event.authenticated_sender.device_id, request)
        reason = self.admission.reserve(key, target)
        return True if reason is None else _drop(event, request, reason)

    async def _prepare(
        self,
        request: _Request,
        config: Config,
        sender: str,
    ) -> tuple[tuple[list[ModelCatalogEntry], str], dict[str, str]]:
        # Prefer an application snapshot over the partial Sliding Sync projection.
        if (room := self.client.rooms.get(request.room_id)) is None:
            raise ToDeviceDroppedError(reason="room_unavailable")
        if (membership := room_membership_snapshot(room)) is not None:
            joined = sender in membership.joined_user_ids
        else:
            joined = (member := room.users.get(sender)) is not None and not member.invited
        if not joined and (membership is not None or room.members_synced):
            raise ToDeviceDroppedError(reason="not_joined")

        snapshot = self.catalog.snapshot(config, upload_icons=joined)
        if (thread_id := request.thread_id) is None:
            return await snapshot, {}
        catalog = asyncio.create_task(snapshot)
        try:
            if (denial := await model_picker_thread_root_denial(self.client, request.room_id, thread_id)) is None:
                overrides = await asyncio.to_thread(resolve_thread_model_override, self.paths, thread_id, config=config)
                return await catalog, overrides.active
        finally:
            catalog.cancel()
            await asyncio.gather(catalog, return_exceptions=True)
        raise ToDeviceDroppedError(reason=denial)

    def _selection(
        self,
        room_id: str,
        config: Config,
        scope: ModelPickerScope,
        thread_overrides: Mapping[str, str],
    ) -> dict[str, object]:
        # One reported override must govern every entity in the picker, never only some of them.
        shared_overrides = {thread_overrides.get(name) for name, _ in scope.entity_user_ids}
        override = shared_overrides.pop() if len(shared_overrides) == 1 else None
        inherited = []
        for name, user_id in scope.entity_user_ids:
            model, source = resolve_inherited_model(config, self.paths, name, room_id)
            inherited.append({"entity": name, "user_id": user_id, **_model_choice("model", model), "source": source})
        return {**_model_choice("override", override), "inherited": inherited}

    async def _respond(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        request: _Request,
        target: PinnedMatrixDevice,
        timing: ToDevicePhaseTiming,
    ) -> int:
        """Send the catalog and return its model count, or raise why the request is dropped."""
        timing.enter("preparation")
        room_id, thread_id = request.room_id, request.thread_id
        config = self.config_getter()
        if len(config.models) > _MAX_MODELS:
            raise ToDeviceDroppedError(reason="too_many_models")
        if not authenticated_sender_matches(self.client, event, target):
            raise ToDeviceDroppedError(reason="sender_device_changed")
        (entries, revision), thread_overrides = await self._prepare(request, config, event.sender)

        timing.enter("scope")
        scope = await validate_model_picker_scope(
            client=self.client,
            config=config,
            runtime_paths=self.paths,
            membership_index=self.membership_index,
            room_id=room_id,
            requester_user_id=event.sender,
            thread_id=None,  # Preparation already proved the root.
        )
        if isinstance(scope, str):
            raise ToDeviceDroppedError(reason=scope)
        selection = await asyncio.to_thread(self._selection, room_id, config, scope, thread_overrides)
        content: dict[str, object] = {
            "version": 1,
            "request_id": request.request_id,
            "room_id": room_id,
            "capabilities": ["model_selection", "thread_model_on_root"],
            "agent_user_ids": list(scope.agent_user_ids),
            "catalog_revision": revision,
            "models": entries,
            "selection": selection,
        }
        if thread_id is not None:
            content["thread_id"] = thread_id
        # Match the transport's default JSON representation, including escapes.
        if len(json.dumps(content).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ToDeviceDroppedError(reason="response_too_large")

        timing.enter("revalidation")
        # Authorize at the NIO handoff; NIO owns preparation and delivery retries.
        if self.config_getter() is not config:
            raise ToDeviceDroppedError(reason="config_changed")
        if not self.answers_in_room(room_id):
            raise ToDeviceDroppedError(reason="scope_changed")
        if not authenticated_sender_matches(self.client, event, target):
            raise ToDeviceDroppedError(reason="sender_device_changed")
        timing.enter("encrypted_send")
        await send_encrypted_to_device(self.client, target, event_type=_RESPONSE_TYPE, content=content)
        return len(entries)

    async def on_event(self, event: nio.AuthenticatedToDeviceEvent) -> None:
        if (request := _parse(event)) is None:
            return
        timing = ToDevicePhaseTiming()
        await self.admission.run_admitted(
            (event.sender, event.authenticated_sender.device_id, request),
            lambda target: self._respond(event, request, target, timing),
            on_drop=lambda reason, received: _drop(event, request, reason, received),
            on_timeout=lambda received: _drop(event, request, "timeout", timing=timing.timeout_fields(received)),
            on_error=lambda exc, received: logger.warning(
                "model_catalog_dropped",
                reason="error",
                error_type=type(exc).__name__,
                **_log_context(event, request, received),
            ),
            on_answered=lambda count, received: logger.info(
                "model_catalog_answered",
                model_count=count,
                **_log_context(event, request),
                **timing.answered_fields(received),
            ),
        )


def register_model_catalog_receiver(
    *,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    config_getter: Callable[[], Config],
    membership_index: AgentReplyMembershipIndex,
    answers_in_room: Callable[[str], bool],
    callback_wrapper: ToDeviceCallbackWrapper,
) -> None:
    """Register discovery on this bot's device, which answers where ``answers_in_room``, before any task is made."""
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
