"""Opt-in schedule history, reconstructed only from retained Matrix state events in the timeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio

from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_messages_page
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE
from mindroom.scheduling.errors import ScheduledTaskStateReadError
from mindroom.scheduling.slots import SETTLED_SCHEDULE_STATUSES
from mindroom.scheduling.tasks import task_records

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.scheduling.tasks import ScheduledTaskRecord

__all__ = ["with_retained_slot_settlements"]


async def with_retained_slot_settlements(
    client: nio.AsyncClient,
    room_id: str,
    runtime_paths: RuntimePaths,
    current: list[ScheduledTaskRecord],
) -> list[ScheduledTaskRecord]:
    """Augment current state with the newest retained settlement per otherwise unknown logical ID."""
    tasks = {task.task_id: task for task in current}
    seen_tokens: set[str] = set()
    token: str | None = None
    while True:
        try:
            page = await raw_room_messages_page(client, room_id, start=token, event_types=(SCHEDULED_SLOT_EVENT_TYPE,))
        except (RoomThreadsPageError, nio.LocalProtocolError) as exc:
            msg = f"Unable to retrieve schedule history: {exc}"
            raise ScheduledTaskStateReadError(msg) from exc
        events = [
            event.source
            for event in page.chunk
            if isinstance(event, nio.Event) and event.source.get("type") == SCHEDULED_SLOT_EVENT_TYPE
        ]
        for task in task_records(room_id, nio.RoomGetStateResponse(events, room_id), runtime_paths, True):
            if task.status in SETTLED_SCHEDULE_STATUSES:
                tasks.setdefault(task.task_id, task)
        token = page.end
        if not token:
            return list(tasks.values())
        if token in seen_tokens:
            msg = "Unable to retrieve schedule history: repeated Matrix pagination cursor"
            raise ScheduledTaskStateReadError(msg)
        seen_tokens.add(token)
