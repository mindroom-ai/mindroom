"""Tests for the scripted model fake."""

import asyncio

import pytest

from mindroom.llm.provider import ModelRequest, StreamEvent, TextDelta
from tests.fakes.scripted_model import ScriptedModel
from tests.support.common import SETTLE_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_stream_assigns_turns_in_request_order_even_when_on_send_finishes_out_of_order() -> None:
    """Each request keeps its scripted turn while overlapping send hooks complete in reverse order."""
    model = ScriptedModel([[TextDelta("first")], [TextDelta("second")]])
    sending_first, sending_second = asyncio.Event(), asyncio.Event()
    release_first, release_second = asyncio.Event(), asyncio.Event()

    async def response(sending: asyncio.Event, release: asyncio.Event) -> list[StreamEvent]:
        async def on_send(_body: object) -> None:
            sending.set()
            await release.wait()

        return [event async for event in model.stream(ModelRequest(messages=[], on_send=on_send))]

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        first = tasks.create_task(response(sending_first, release_first))
        await sending_first.wait()
        second = tasks.create_task(response(sending_second, release_second))
        await sending_second.wait()
        release_second.set()
        second_events = await second
        release_first.set()

    assert (first.result(), second_events) == ([TextDelta("first")], [TextDelta("second")])
