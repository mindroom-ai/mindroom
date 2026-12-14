"""What an agent's terminal stream and workspace change stream share."""

from __future__ import annotations

import asyncio
from unittest.mock import create_autospec

import anyio
import pytest
from fastapi import WebSocket

from mindroom.api import agent_streams


@pytest.mark.asyncio
async def test_a_close_reason_is_cut_to_whole_characters_a_close_frame_holds() -> None:
    """A close frame holds at most 123 bytes of reason, so a longer one loses its tail, never half a character."""
    websocket = create_autospec(WebSocket, instance=True, spec_set=True)

    await agent_streams.close(websocket, 1013, "é" * 100)

    websocket.close.assert_awaited_once_with(1013, "é" * 61)


@pytest.mark.asyncio
async def test_until_first_drains_sibling_under_cancellation() -> None:
    """Cancel the scope during sibling cleanup, after the first part returned normally."""
    started, draining, proceed, drained = (asyncio.Event() for _ in range(4))
    scope = anyio.CancelScope()

    async def first() -> None:
        await started.wait()

    async def sibling() -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await proceed.wait()
            drained.set()

    async def cancel_during_drain() -> None:
        await draining.wait()
        scope.cancel()
        proceed.set()

    async with asyncio.timeout(5), anyio.create_task_group() as group:
        group.start_soon(cancel_during_drain)
        with scope:
            await agent_streams.until_first(first(), sibling())

        assert scope.cancelled_caught
        assert drained.is_set()
