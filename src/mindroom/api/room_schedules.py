"""Read local schedule run telemetry as a Matrix room member."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from mindroom.api.config_lifecycle import api_runtime_paths
from mindroom.plugin_http import ClientUser, require_room_member
from mindroom.scheduling.run_telemetry import get_room_schedule_telemetry

router = APIRouter(prefix="/api/rooms/{room_id}", tags=["room-schedules"])
_Member = Annotated[ClientUser, Depends(require_room_member)]
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class ScheduleStatusRow:
    """A schedule's local status with UTC epoch-millisecond timestamps."""

    run_count: int
    last_fired_at: int | None
    last_completed_at: int | None
    last_outcome: str | None
    last_error: str | None
    next_run_at: int | None


def _epoch_ms(value: datetime | None) -> int | None:
    return (value - _EPOCH) // timedelta(milliseconds=1) if value is not None else None


@router.get("/schedules/status")
async def list_room_schedule_status(
    request: Request,
    _member: _Member,
    room_id: str,
) -> dict[str, dict[str, ScheduleStatusRow]]:
    """Return status for the locally observed schedules in this room only."""
    telemetry = await asyncio.to_thread(get_room_schedule_telemetry, api_runtime_paths(request), room_id)
    return {
        "tasks": {
            task_id: ScheduleStatusRow(
                run_count=run.run_count,
                last_fired_at=_epoch_ms(run.last_fired_at),
                last_completed_at=_epoch_ms(run.last_completed_at),
                last_outcome=run.last_outcome,
                # Current membership does not grant access to raw diagnostics or pre-join failures' details.
                last_error=None,
                next_run_at=_epoch_ms(run.next_run_at),
            )
            for task_id, run in telemetry.items()
        },
    }
