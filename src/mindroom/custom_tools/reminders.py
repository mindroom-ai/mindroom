"""Native requester-owned message reminders from an agent turn."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Literal

import nio
from aiohttp import ClientError
from pydantic import ValidationError

from mindroom.custom_tools.attachment_helpers import requester_joined_target_room
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.rooms import is_dm_room
from mindroom.reminders.delivery import is_private_dm
from mindroom.reminders.models import PublicStatus, ReminderCreateRequest, ReminderUpdateRequest, room_id
from mindroom.reminders.store import QuotaExceededError, ReminderConflictError, ReminderNotFoundError, ReminderStore
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.native_helpers import validate_action_params
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["RemindersTools"]

_Action = Literal["create", "list", "update", "cancel"]
_ALLOWED = {
    "create": "room_id event_id thread_root_id due_at note",
    "list": "room_id status cursor",
    "update": "reminder_id due_at note clear_note",
    "cancel": "reminder_id",
}
_REQUIRED = {"create": "due_at", "update": "reminder_id", "cancel": "reminder_id"}
_RECEIPT_FIELDS = {"reminder_id", "due_at", "status"}


def _payload(status: str, **fields: object) -> str:
    return custom_tool_payload("reminders", status, **fields)


async def _source_event(context: ToolRuntimeContext) -> str | None:
    event = context.reply_to_event_id
    if event is None:
        return None
    try:
        relation = await context.relations.event_info(context.room_id, event)
    except (ClientError, nio.LocalProtocolError, RuntimeError, TimeoutError):
        return event
    return (relation.reply_to_event_id or event) if relation is not None and not relation.is_thread_fallback else event


async def _is_owner_private_dm(context: ToolRuntimeContext, owner: str) -> bool:
    try:
        return (
            await is_dm_room(context.client, context.room_id) is True
            and await is_private_dm(context.client, context.room_id, context.client.user_id, owner) is True
        )
    except (ClientError, nio.LocalProtocolError, TimeoutError):
        return False


class RemindersTools(Toolkit):
    """Create and manage private reminders belonging only to the current human requester."""

    offer_output_path = False

    def __init__(self) -> None:
        super().__init__(name="reminders", tools=[self.reminders])

    @tool(required_capability=lambda args: None if args.get("action") == "list" else AUTOMATION_WRITE_CAPABILITY)
    async def reminders(  # noqa: C901, PLR0911 - independent validation and error outcomes
        self,
        action: _Action,
        *,
        room_id: str | None = None,
        event_id: str | None = None,
        thread_root_id: str | None = None,
        due_at: str | None = None,
        note: str | None = None,
        reminder_id: str | None = None,
        clear_note: bool | None = None,
        status: PublicStatus | None = None,
        cursor: str | None = None,
    ) -> str:
        """Manage the requester's private, server-delivered reminders for Matrix messages.

        - `create`: set a reminder with `due_at` (ISO-8601 with time zone), optionally `room_id`, `event_id`, `thread_root_id`, and `note`. In this room, the event defaults to the replied-to message or current message. Another room requires an explicit event ID. Use only a note supplied by the requester; never copy or summarize the source message as a note.
        - `list`: list reminders, optionally filtered by `room_id` or `status` and paged with `cursor`. Shared-room lists are restricted to the current room and hide notes. Use a private DM for all rooms and notes.
        - `update`: change a pending reminder by `reminder_id`, with `due_at`, `note`, or `clear_note=true`. Only use a note supplied by the requester. Shared rooms hide notes and omit source room and event details when updating another room's reminder. Use a private DM for full records.
        - `cancel`: cancel a pending reminder by `reminder_id`.
        """
        params: dict[str, str | bool | None] = {
            "room_id": room_id,
            "event_id": event_id,
            "thread_root_id": thread_root_id,
            "due_at": due_at,
            "note": note,
            "reminder_id": reminder_id,
            "clear_note": clear_note,
            "status": status,
            "cursor": cursor,
        }
        if error := validate_action_params("reminders", action, _ALLOWED, params, required_by_action=_REQUIRED):
            return _payload("error", message=error)
        if isinstance(context := tool_context_or_error(_payload, "Reminders"), str):
            return context
        owner = canonical_human_requester_id(context.requester_id, context.current_config, context.runtime_paths)
        if owner is None:
            return _payload("error", message="Reminders require a human requester.")
        if action != "list" and context.turn_restrictions.denies(AUTOMATION_WRITE_CAPABILITY):
            return _payload("error", message="This turn may not write reminders.")
        store = ReminderStore(context.runtime_paths)
        try:
            if action == "create":
                return await _create(context, store, owner, params)
            if action == "list":
                return await _list(context, store, owner, room=room_id, status=status, cursor=cursor)
            assert reminder_id is not None
            return await _change(context, store, owner, action, reminder_id, params)
        except (QuotaExceededError, ReminderConflictError, ReminderNotFoundError) as exc:
            return _payload("error", message=str(exc))
        except (sqlite3.Error, OSError):
            return _payload("error", message="Reminder storage is unavailable.")
        except (ClientError, nio.LocalProtocolError, TimeoutError):
            return _payload("error", message="Room membership could not be verified.")
        except ValidationError as exc:
            return _payload("error", message="Invalid reminder input.", fields=[err["loc"] for err in exc.errors()])
        except ValueError as exc:
            return _payload("error", message=str(exc))


async def _create(
    context: ToolRuntimeContext,
    store: ReminderStore,
    owner: str,
    params: dict[str, str | bool | None],
) -> str:
    target = params["room_id"] if params["room_id"] is not None else context.room_id
    event, thread = params["event_id"], params["thread_root_id"]
    if target == context.room_id and event is None:
        event = await _source_event(context)
        thread = thread if thread is not None else context.resolved_thread_id
    if event is None:
        return _payload("error", message="An explicit event_id is required without a same-room target.")
    body = ReminderCreateRequest.model_validate(
        {
            "room_id": target,
            "event_id": event,
            "thread_root_id": thread,
            "due_at": params["due_at"],
            "note": params["note"],
        },
    )
    if not await _joined(context, body.room_id):
        return _payload("error", message="You must be joined to the target room.")
    record = await store.create(owner, body)
    if context.orchestrator is not None:
        context.orchestrator.reminders.notify_work()
    if record.room_id != context.room_id and not await _is_owner_private_dm(context, owner):
        return _payload("ok", reminder=record.public().model_dump(mode="json", include=_RECEIPT_FIELDS))
    return _payload("ok", reminder=record.public().model_dump(mode="json", exclude={"note"}))


async def _change(
    context: ToolRuntimeContext,
    store: ReminderStore,
    owner: str,
    action: Literal["update", "cancel"],
    reminder_id: str,
    params: dict[str, str | bool | None],
) -> str:
    if action == "cancel":
        await store.cancel(owner, reminder_id)
        return _payload("ok", reminder_id=reminder_id, cancelled=True)
    record = await store.update(owner, reminder_id, _update_body(params))
    if context.orchestrator is not None:
        context.orchestrator.reminders.notify_work()
    private_dm = await _is_owner_private_dm(context, owner)
    if private_dm or record.room_id == context.room_id:
        exclude = None if private_dm else {"note"}
        return _payload("ok", reminder=record.public().model_dump(mode="json", exclude=exclude))
    public = record.public().model_dump(mode="json", include=_RECEIPT_FIELDS)
    return _payload("ok", reminder=public)


async def _joined(context: ToolRuntimeContext, room: str) -> bool:
    return await requester_joined_target_room(context, room, strict=room != context.room_id)


async def _list(
    context: ToolRuntimeContext,
    store: ReminderStore,
    owner: str,
    *,
    room: str | None,
    status: PublicStatus | None,
    cursor: str | None,
) -> str:
    private_dm = await _is_owner_private_dm(context, owner)
    effective_room = room_id(room) if room is not None else None
    if not private_dm:
        if effective_room is not None and effective_room != context.room_id:
            return _payload("error", message="Listing reminders for another room is only available in a private DM.")
        effective_room = context.room_id
    records, next_cursor = await store.list_paginated(owner, room=effective_room, status=status, cursor=cursor)
    exclude = None if private_dm else {"note"}
    return _payload(
        "ok",
        items=[record.public().model_dump(mode="json", exclude=exclude) for record in records],
        next_cursor=next_cursor,
    )


def _update_body(params: dict[str, str | bool | None]) -> ReminderUpdateRequest:
    due_at, note = params["due_at"], params["note"]
    clear_note = params["clear_note"]
    if clear_note and note is not None:
        msg = "Use either note or clear_note, not both."
        raise ValueError(msg)
    fields: dict[str, str | bool | None] = {}
    if due_at is not None:
        fields["due_at"] = due_at
    if note is not None or clear_note:
        fields["note"] = note
    if not fields:
        msg = "Specify due_at, note, or clear_note to update."
        raise ValueError(msg)
    return ReminderUpdateRequest.model_validate(fields)
