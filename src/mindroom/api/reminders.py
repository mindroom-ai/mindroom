"""Owner-scoped reminder routes for direct HTTPS and Matrix Olm HTTP."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.plugin_http import ClientUser, require_client_user
from mindroom.reminders.models import (
    EventID,
    PublicStatus,
    ReminderCreateRequest,
    ReminderListResponse,
    ReminderPublic,
    ReminderUpdateRequest,
    RoomID,
    parse_cursor,
    user_id,
)
from mindroom.reminders.store import QuotaExceededError, ReminderConflictError, ReminderNotFoundError, ReminderStore
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.room_agent_access import admission_room_members

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["router"]

router = APIRouter(prefix="/api/reminders", tags=["reminders"])


@dataclass(frozen=True, slots=True)
class _OwnerStore:
    caller_id: str
    user_id: str
    store: ReminderStore


async def _authorize(request: Request, user: Annotated[ClientUser, Depends(require_client_user)]) -> _OwnerStore:
    snapshot = bind_current_request_snapshot(request)
    config, paths = snapshot.runtime_config, snapshot.runtime_paths
    if config is None:
        raise HTTPException(503, "Reminders are unavailable.")
    owner = canonical_human_requester_id(user.user_id, config, paths)
    if owner is None:
        raise HTTPException(403, "Reminders require a human requester.")
    try:
        user_id(owner)
    except ValueError:
        raise HTTPException(403, "Reminders require a valid human requester.") from None
    return _OwnerStore(caller_id=user.user_id, user_id=owner, store=ReminderStore(paths))


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except ReminderNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except (QuotaExceededError, ReminderConflictError) as exc:
        raise HTTPException(409, str(exc)) from None
    except (OSError, sqlite3.Error):
        raise HTTPException(503, "Reminder storage is unavailable.") from None
    except ValueError:
        raise HTTPException(422, "Invalid reminder input.") from None


def _wake(request: Request) -> None:
    runtime = app_state(request.app).embedded
    if runtime is not None and runtime.reminders is not None:
        runtime.reminders.notify_work()


@router.post("", status_code=201)
async def _create_reminder(
    request: Request,
    owner: Annotated[_OwnerStore, Depends(_authorize)],
    body: ReminderCreateRequest,
) -> ReminderPublic:
    """Create a reminder for a message in a room the caller has joined."""
    await admission_room_members(request, owner.caller_id, body.room_id)
    with _errors():
        record = await owner.store.create(owner.user_id, body)
    _wake(request)
    return record.public()


@router.get("")
async def _list_reminders(
    owner: Annotated[_OwnerStore, Depends(_authorize)],
    status: PublicStatus | None = None,
    room_id: RoomID | None = None,
    event_id: EventID | None = None,
    cursor: Annotated[str | None, Query(max_length=48)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ReminderListResponse:
    """Page through the caller's reminders in due-time order."""
    with _errors():
        records, next_cursor = await owner.store.list_paginated(
            owner.user_id,
            status=status,
            room=room_id,
            event=event_id,
            after=parse_cursor(cursor) if cursor is not None else None,
            limit=limit,
        )
    return ReminderListResponse(items=[record.public() for record in records], next_cursor=next_cursor)


@router.patch("/{reminder_id}")
async def _update_reminder(
    request: Request,
    owner: Annotated[_OwnerStore, Depends(_authorize)],
    reminder_id: str,
    body: ReminderUpdateRequest,
) -> ReminderPublic:
    """Change the due time or note on a pending reminder."""
    with _errors():
        record = await owner.store.update(owner.user_id, reminder_id, body)
    _wake(request)
    return record.public()


@router.delete("/{reminder_id}", status_code=204)
async def _cancel_reminder(owner: Annotated[_OwnerStore, Depends(_authorize)], reminder_id: str) -> None:
    """Cancel the caller's pending reminder, or confirm an earlier cancellation."""
    with _errors():
        await owner.store.cancel(owner.user_id, reminder_id)
