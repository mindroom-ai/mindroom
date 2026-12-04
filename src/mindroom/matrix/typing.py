"""Typing indicator management for Matrix agents."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import nio

from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.logging_config import get_logger
from mindroom.matrix.client_session import MindRoomAsyncClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

__all__ = ["typing_indicator"]

logger = get_logger(__name__)

_MAX_REFRESH_INTERVAL_SECONDS = 15


@dataclass
class _TypingState:
    """One shared typing lease for a Matrix user in one room."""

    references: int
    timeout_seconds: int
    started: asyncio.Future[None]
    log_context: dict[str, object]
    refresh_task: asyncio.Task[None] | None = None
    stopping: asyncio.Future[None] | None = None
    # Set when a joiner raises ``timeout_seconds``. The refresh loop waits on it
    # instead of a bare sleep so a longer-lived turn re-sends typing at its own
    # timeout immediately rather than inheriting the creating turn's shorter one.
    timeout_raised: asyncio.Event = field(default_factory=asyncio.Event)


_ACTIVE_TYPING: dict[tuple[nio.AsyncClient, str], _TypingState] = {}


def _typing_log_fields(
    log_context: Mapping[str, object],
    *,
    room_id: str,
    typing: bool,
) -> dict[str, object]:
    """Return stable response attribution for one typing event."""
    return {**log_context, "room_id": room_id, "typing": typing}


async def _set_typing(
    client: nio.AsyncClient,
    room_id: str,
    *,
    typing: bool,
    timeout_seconds: int,
    log_context: Mapping[str, object],
) -> None:
    """Set typing status for a user in a room.

    Args:
        client: Matrix client instance
        room_id: Room to show typing indicator in
        typing: Whether to show or hide typing indicator
        timeout_seconds: How long the typing indicator should last (in seconds)
        log_context: Stable attribution for this typing lease

    """
    timeout_ms = timeout_seconds * 1000
    response = await client.room_typing(room_id, typing, timeout_ms)
    log_fields = _typing_log_fields(log_context, room_id=room_id, typing=typing)
    if isinstance(response, nio.RoomTypingError):
        logger.warning(
            "Failed to set typing status",
            error=response.message,
            **log_fields,
        )
    else:
        logger.debug("Set typing status", **log_fields)


async def _refresh_typing(
    client: nio.AsyncClient,
    room_id: str,
    *,
    state: _TypingState,
) -> None:
    """Start and keep refreshing one shared Matrix typing indicator.

    The lease outlives individual turns, so a failed request must not end the
    loop: later holders joining this lease would otherwise never see typing
    again. Every attempt is best-effort and the next tick simply retries.

    A joiner asking for a longer timeout sets ``timeout_raised``, which cuts the
    current sleep short so the next request goes out at the new timeout instead
    of leaving a long turn on the creating turn's shorter one.
    """
    while True:
        state.timeout_raised.clear()
        sent_timeout_seconds = state.timeout_seconds
        try:
            await _set_typing(
                client,
                room_id,
                typing=True,
                timeout_seconds=sent_timeout_seconds,
                log_context=state.log_context,
            )
        except asyncio.CancelledError:
            if not state.started.done():
                state.started.cancel()
            raise
        except Exception:
            process_shutdown_fenced = (
                isinstance(client, MindRoomAsyncClient) and client.process_shutdown_transport_fenced
            )
            logger.warning(
                "Failed to set typing indicator",
                **_typing_log_fields(state.log_context, room_id=room_id, typing=True),
                exc_info=not process_shutdown_fenced,
            )
        if not state.started.done():
            state.started.set_result(None)
        with suppress(TimeoutError):
            await asyncio.wait_for(
                state.timeout_raised.wait(),
                timeout=min(sent_timeout_seconds / 2, _MAX_REFRESH_INTERVAL_SECONDS),
            )


async def _acquire_typing_state(
    client: nio.AsyncClient,
    room_id: str,
    *,
    timeout_seconds: int,
    log_context: Mapping[str, object],
) -> tuple[tuple[nio.AsyncClient, str], _TypingState]:
    """Acquire one process-local typing lease after any prior stop completes."""
    key = (client, room_id)
    while (state := _ACTIVE_TYPING.get(key)) is not None:
        if state.stopping is not None:
            await asyncio.shield(state.stopping)
            continue
        state.references += 1
        if timeout_seconds > state.timeout_seconds:
            state.timeout_seconds = timeout_seconds
            state.timeout_raised.set()
        return key, state

    started = asyncio.get_running_loop().create_future()
    state = _TypingState(
        references=1,
        timeout_seconds=timeout_seconds,
        started=started,
        log_context=dict(log_context),
    )
    state.refresh_task = asyncio.create_task(
        _refresh_typing(
            client,
            room_id,
            state=state,
        ),
    )
    _ACTIVE_TYPING[key] = state
    return key, state


async def _release_typing_state(
    key: tuple[nio.AsyncClient, str],
    state: _TypingState,
) -> None:
    """Release a typing lease and stop Matrix typing after the final user."""
    state.references -= 1
    if state.references > 0:
        return
    # Publish the stop intent in the same tick as the decrement. A joiner that
    # runs before this is set would otherwise see references == 0 with no
    # stopping future, take the acquire fast path, and bind to a lease that is
    # already committed to sending typing=False underneath it.
    state.stopping = asyncio.get_running_loop().create_future()
    refresh_task = state.refresh_task
    assert refresh_task is not None
    refresh_task.cancel()
    with suppress(asyncio.CancelledError):
        await refresh_task
    client, room_id = key
    try:
        if not current_task_is_process_shutdown():
            try:
                await _set_typing(
                    client,
                    room_id,
                    typing=False,
                    timeout_seconds=state.timeout_seconds,
                    log_context=state.log_context,
                )
            except Exception:
                logger.warning(
                    "Failed to stop typing indicator",
                    **_typing_log_fields(state.log_context, room_id=room_id, typing=False),
                    exc_info=True,
                )
    finally:
        if _ACTIVE_TYPING.get(key) is state:
            del _ACTIVE_TYPING[key]
        state.stopping.set_result(None)


@asynccontextmanager
async def typing_indicator(
    client: nio.AsyncClient,
    room_id: str,
    timeout_seconds: int = 30,
    *,
    log_context: Mapping[str, object],
) -> AsyncGenerator[None]:
    """Context manager for showing typing indicator while processing.

    Usage:
        async with typing_indicator(client, room_id, log_context={}):
            # Do work here - typing indicator shown
            response = await generate_response()
        # Typing indicator automatically stopped

    Args:
        client: Matrix client instance
        room_id: Room to show typing indicator in
        timeout_seconds: How long each typing notification lasts
        log_context: Stable response attribution for typing log events

    """
    key, state = await _acquire_typing_state(
        client,
        room_id,
        timeout_seconds=timeout_seconds,
        log_context=log_context,
    )
    try:
        await asyncio.shield(state.started)
        yield
    finally:
        await _release_typing_state(key, state)
