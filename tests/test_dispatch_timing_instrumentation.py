"""Tests for opt-in tool-dispatch timing instrumentation."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest

from mindroom import ai as ai_module
from mindroom.config.plugin import PluginEntryConfig
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.runs import ToolExecution
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.streaming import _queue_delivery_request
from mindroom.tool_system.runtime_context import detached_tool_scope
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_tool_helpers import tool_policy

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext, ToolEnvironmentContext


def _record_timing_event(
    events: list[tuple[str, dict[str, object]]],
    event_name: str,
    **event_data: object,
) -> None:
    events.append((event_name, event_data))


@pytest.mark.asyncio
async def test_stream_processing_marks_tool_call_started() -> None:
    """AI stream processing should mark tool dispatch start and completion."""
    timing_events: list[tuple[str, dict[str, object]]] = []

    async def stream() -> AsyncIterator[object]:
        tool = ToolExecution(
            tool_name="run_shell_command",
            tool_args={"cmd": "date +%s.%N"},
            tool_call_id="call-1",
        )
        yield ToolStarted(call=tool.call)
        yield ToolStarted(
            call=ToolExecution(
                tool_name="run_shell_command",
                tool_args={"cmd": "date +%s.%N"},
                tool_call_id="call-2",
            ).call,
        )
        yield ToolCompleted(
            call=ToolExecution(
                tool_name="run_shell_command",
                tool_args={"cmd": "date +%s.%N"},
                tool_call_id="call-1",
                result="ok",
            ).call,
        )

    with patch(
        "mindroom.ai.emit_timing_event",
        side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
    ):
        chunks = [
            chunk
            async for chunk in ai_module._process_stream_events(
                stream(),
                state=ai_module._StreamingAttemptState(),
                show_tool_calls=True,
                show_reasoning=False,
                agent_name="code",
            )
        ]

    assert len(chunks) == 3
    assert timing_events == [
        (
            "Dispatch tool-call timing",
            {
                "phase": "tool_call_started",
                "agent_name": "code",
                "tool_name": "run_shell_command",
                "tool_call_id": "call-1",
                "show_tool_calls": True,
            },
        ),
        (
            "Dispatch tool-call timing",
            {
                "phase": "tool_call_started",
                "agent_name": "code",
                "tool_name": "run_shell_command",
                "tool_call_id": "call-2",
                "show_tool_calls": True,
            },
        ),
        (
            "Dispatch tool-call timing",
            {
                "phase": "tool_call_completed",
                "agent_name": "code",
                "tool_name": "run_shell_command",
                "tool_call_id": "call-1",
                "show_tool_calls": True,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_queue_delivery_request_marks_enqueued_delivery() -> None:
    """Streaming delivery requests should expose when tool-trace Matrix delivery is queued."""
    timing_events: list[tuple[str, dict[str, object]]] = []
    delivery_queue: asyncio.Queue[object | None] = asyncio.Queue()

    with patch(
        "mindroom.streaming.emit_timing_event",
        side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
    ):
        capture_completion = _queue_delivery_request(
            delivery_queue,
            progress_hint=True,
            boundary_refresh=True,
            wait_for_capture=True,
        )

    assert capture_completion is not None
    capture_completion.set_result(None)
    request = delivery_queue.get_nowait()
    assert request is not None
    assert timing_events == [
        (
            "Dispatch tool delivery timing",
            {
                "phase": "queued",
                "queue_size": 1,
                "progress_hint": True,
                "force_refresh": False,
                "boundary_refresh": True,
                "phase_boundary_flush": False,
                "allow_empty_progress": False,
                "wait_for_capture": True,
            },
        ),
    ]


@pytest.mark.asyncio
async def test_send_message_result_marks_prepare_and_send_phases() -> None:
    """Matrix sends should mark large-message prep and room-send boundaries."""
    timing_events: list[tuple[str, dict[str, object]]] = []
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_test:localhost"
    room = Mock()
    room.encrypted = False
    client.rooms = {"!room:localhost": room}
    client.room_send.return_value = nio.RoomSendResponse("$evt:localhost", "!room:localhost")
    prepared_content = {"body": "hello", "msgtype": "m.text"}

    with (
        patch("mindroom.matrix.client_delivery.prepare_large_message", new=AsyncMock(return_value=prepared_content)),
        patch(
            "mindroom.matrix.client_delivery.emit_timing_event",
            side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
        ),
    ):
        result = await send_message_result(
            client,
            "!room:localhost",
            {"body": "hello", "msgtype": "m.text"},
            provenance=SYSTEM_OUTPUT,
        )

    assert result is not None
    assert result.event_id == "$evt:localhost"
    assert timing_events == [
        (
            "Matrix send timing",
            {"phase": "prepare_start", "room_id": "!room:localhost", "message_type": "m.room.message"},
        ),
        (
            "Matrix send timing",
            {"phase": "prepare_finish", "room_id": "!room:localhost", "message_type": "m.room.message"},
        ),
        (
            "Matrix send timing",
            {
                "phase": "send_start",
                "room_id": "!room:localhost",
                "message_type": "m.room.message",
                "cache_bypass": False,
            },
        ),
        (
            "Matrix send timing",
            {
                "phase": "send_finish",
                "room_id": "!room:localhost",
                "message_type": "m.room.message",
                "cache_bypass": False,
                "outcome": "sent",
                "event_id": "$evt:localhost",
            },
        ),
    ]


@pytest.mark.asyncio
async def test_tool_hook_bridge_marks_hook_and_tool_entry() -> None:
    """Agno tool-hook bridging should mark before-hook timing and actual tool entry."""
    timing_events: list[tuple[str, dict[str, object]]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        assert ctx.tool_name == "echo"

    registry = HookRegistry.from_plugins(
        [
            SimpleNamespace(
                name="tool-policy",
                discovered_hooks=(before,),
                discovered_automations=(),
                entry_config=PluginEntryConfig(path="./plugins/tool-policy", settings={}),
                plugin_order=0,
            ),
        ],
    )
    bridge = tool_policy(registry)

    async def echo(text: str) -> str:
        return text.upper()

    with (
        detached_tool_scope(ToolExecutionIdentity("matrix", "code", None, None, None, None, None)),
        patch(
            "mindroom.tool_system.tool_hooks.emit_timing_event",
            side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
        ),
    ):
        result = await bridge("echo", echo, {"text": "hello"})

    assert result == "HELLO"
    assert [
        (event_name, event_data["phase"])
        for event_name, event_data in timing_events
        if event_name == "Tool hook dispatch timing"
    ] == [
        ("Tool hook dispatch timing", "bridge_entry"),
        ("Tool hook dispatch timing", "before_hooks_start"),
        ("Tool hook dispatch timing", "before_hooks_finish"),
        ("Tool hook dispatch timing", "tool_entry"),
        ("Tool hook dispatch timing", "bridge_finish"),
    ]
    before_finish = timing_events[2][1]
    assert before_finish["tool_name"] == "echo"
    assert before_finish["agent_name"] == "code"
    assert before_finish["declined"] is False
    assert isinstance(before_finish["duration_ms"], float)
    bridge_finish = timing_events[-1][1]
    assert bridge_finish["tool_name"] == "echo"
    assert bridge_finish["agent_name"] == "code"
    assert bridge_finish["outcome"] == "success"
    assert isinstance(bridge_finish["result_ready_ms"], float)
    assert isinstance(bridge_finish["total_bridge_ms"], float)
    assert isinstance(bridge_finish["before_hooks_ms"], float)
    assert isinstance(bridge_finish["tool_body_ms"], float)
    assert timing_events[0][1]["has_environment_hooks"] is False
    assert bridge_finish["environment_hooks_ms"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (ValueError("boom"), "error"),
        (ToolOutcome(content="❌ Scheduled call `task-1` failed: boom", is_error=True), "error"),
        (ToolOutcome(content="✅ Scheduled call `task-1` ran."), "success"),
    ],
    ids=["raised", "failed_outcome", "outcome"],
)
async def test_tool_hook_bridge_finishes_a_call_as_an_error_when_it_failed(
    answer: ValueError | ToolOutcome,
    outcome: str,
) -> None:
    """A call that raised and one that answered with a failed outcome finish their timing as an ``error``."""
    timing_events: list[tuple[str, dict[str, object]]] = []

    async def run(**_kwargs: object) -> ToolOutcome:
        if isinstance(answer, ValueError):
            raise answer
        return answer

    bridge = tool_policy(HookRegistry.empty())
    with patch(
        "mindroom.tool_system.tool_hooks.emit_timing_event",
        side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
    ):
        if isinstance(answer, ValueError):
            with pytest.raises(ValueError, match="boom"):
                await bridge("run_scheduled_call", run, {})
        else:
            assert await bridge("run_scheduled_call", run, {}) is answer

    [bridge_finish] = [
        event_data for _event_name, event_data in timing_events if event_data["phase"] == "bridge_finish"
    ]
    assert bridge_finish["outcome"] == outcome


@pytest.mark.asyncio
async def test_tool_hook_bridge_times_the_environment_hooks() -> None:
    """A call with environment hooks reports them at entry and their duration at finish, apart from the tool body."""
    timing_events: list[tuple[str, dict[str, object]]] = []

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def environment(ctx: ToolEnvironmentContext) -> None:
        ctx.set_env("PLUGIN_VALUE", "set")

    registry = HookRegistry.from_plugins(
        [
            SimpleNamespace(
                name="tool-environment",
                discovered_hooks=(environment,),
                discovered_automations=(),
                entry_config=PluginEntryConfig(path="./plugins/tool-environment", settings={}),
                plugin_order=0,
            ),
        ],
    )

    async def echo(text: str) -> str:
        return text

    with patch(
        "mindroom.tool_system.tool_hooks.emit_timing_event",
        side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
    ):
        await tool_policy(registry)("echo", echo, {"text": "hello"})

    phases = {event_data["phase"]: event_data for _event_name, event_data in timing_events}
    assert phases["bridge_entry"]["has_environment_hooks"] is True
    environment_hooks_ms = phases["bridge_finish"]["environment_hooks_ms"]
    assert isinstance(environment_hooks_ms, float)
    assert environment_hooks_ms >= 0


@pytest.mark.asyncio
async def test_tool_hook_bridge_times_blocked_after_hooks_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocked calls should not attribute after-hook latency to the blocking phase."""
    timing_events: list[tuple[str, dict[str, object]]] = []
    after_seen: list[tuple[bool, object | None, float]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        ctx.decline("policy blocked the tool")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        after_seen.append((ctx.blocked, ctx.result, ctx.duration_ms))

    registry = HookRegistry.from_plugins(
        [
            SimpleNamespace(
                name="tool-policy",
                discovered_hooks=(before, after),
                discovered_automations=(),
                entry_config=PluginEntryConfig(path="./plugins/tool-policy", settings={}),
                plugin_order=0,
            ),
        ],
    )
    bridge = tool_policy(registry)
    next_func = AsyncMock(return_value="should not run")
    perf_counter = Mock(
        side_effect=[
            100.000,  # bridge start
            100.001,  # outer before-hooks start
            100.002,  # before-hooks timing event start
            100.003,  # before-hooks timing event finish
            100.004,  # outer before-hooks finish
            100.005,  # result ready
            100.006,  # after-hooks start
            100.026,  # after-hooks finish
            100.027,  # bridge finish
        ],
    )
    monkeypatch.setattr(time, "perf_counter", perf_counter)

    with patch(
        "mindroom.tool_system.tool_hooks.emit_timing_event",
        side_effect=lambda *args, **kwargs: _record_timing_event(timing_events, *args, **kwargs),
    ):
        result = await bridge("read_file", next_func, {"path": "secret.txt"})

    assert next_func.await_count == 0
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert after_seen == [(True, result.content, 5.0)]
    bridge_finish = next(
        event_data
        for event_name, event_data in timing_events
        if event_name == "Tool hook dispatch timing" and event_data["phase"] == "bridge_finish"
    )
    assert bridge_finish["outcome"] == "blocked_before_hooks"
    assert bridge_finish["before_hooks_ms"] == 3.0
    assert bridge_finish["result_ready_ms"] == 5.0
    assert bridge_finish["after_hooks_ms"] == 20.0
    assert "approval_ms" not in bridge_finish
    assert bridge_finish["tool_body_ms"] is None
