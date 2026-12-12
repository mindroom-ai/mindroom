"""Background retention for room files, independent of HTTP serving."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.logging_config import get_logger
from mindroom.room_files import store
from mindroom.room_files.models import RoomFilesError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mindroom.constants import RuntimePaths

__all__ = ["room_files_maintenance"]

_MAINTENANCE_SECONDS = 3600
logger = get_logger(__name__)


@asynccontextmanager
async def room_files_maintenance(get_runtime_paths: Callable[[], RuntimePaths]) -> AsyncIterator[None]:
    """Start hourly trash maintenance and stop and join its worker at shutdown."""
    stop = asyncio.Event()
    stop_worker = Event()

    async def maintain() -> None:
        purge = partial(store.purge_expired_trash, stop=stop_worker, sweep=store.OrphanSweep())
        while not stop.is_set():
            try:
                await run_blocking_until_complete(purge, get_runtime_paths().storage_root)
            except RoomFilesError as error:
                logger.warning("Room-file maintenance failed", error_type=type(error).__name__)
            except Exception as error:
                logger.exception("Room-file maintenance failed", error_type=type(error).__name__)
            with suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=_MAINTENANCE_SECONDS)

    task = asyncio.create_task(maintain(), name="room_files_maintenance")
    try:
        yield
    finally:
        stop_worker.set()
        stop.set()
        await task
