"""Direct unit tests for the streaming state machine in mindroom.streaming.

These tests drive send_streaming_response with a scripted chunk stream and a
fake Matrix seam (patched send/edit results), asserting the exact ordered
sequence of send and edit calls the state machine produces.
"""

from __future__ import annotations

import asyncio
import itertools
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import interactive
from mindroom import streaming as streaming_mod
from mindroom.cancellation import _SYNC_RESTART_CANCEL_MSG, USER_STOP_CANCEL_MSG, request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.llm.events import ReportedCall, RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.matrix import message_builder
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.large_messages import _oversized_nonterminal_streaming_edit_next_allowed_at
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix_content_keys import STREAM_STATUS_KEY, STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING
from mindroom.matrix_content_keys import TOOL_TRACE_CONTENT_KEY as _TOOL_TRACE_KEY
from mindroom.message_target import MessageTarget
from mindroom.reply_presentation import (
    _RESTART_INTERRUPTED_RESPONSE_NOTE,
    Presentation,
    Segment,
    after_restart,
    render_body,
)
from mindroom.reply_presentation import PROGRESS_PLACEHOLDER as _PROGRESS_PLACEHOLDER
from mindroom.streaming import (
    PausePresentationError,
    StreamCompletion,
    StreamingDeliveryError,
    _StreamingResponse,
    send_streaming_response,
    stream_progress_edits,
)
from mindroom.timing import DispatchPipelineTiming
from mindroom.tool_system.events import (
    StreamingLifecycleSuspensionError,
    StreamingPresentation,
    StructuredStreamChunk,
    ToolTraceEntry,
)
from mindroom.tool_system.events import tool_traces_match as _tool_traces_match
from mindroom.tool_system.runtime_context import WorkerProgressEvent, get_worker_progress_pump
from mindroom.workers.models import WorkerReadyProgress
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.streaming_helpers import FakeReplyRecords, reply_hooks
from tests.support.delivery import push_stream_chunk

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager

    from mindroom.streaming import ProgressPublisher
    from tests.streaming_helpers import ReplyStreamHooks


@dataclass(frozen=True)
class _GatewayOp:
    """One recorded send or edit that reached the fake Matrix seam."""

    kind: Literal["send", "edit"]
    content: dict[str, Any]
    display_text: str
    event_id: str | None = None


class _FakeGateway:
    """Record the ordered send/edit calls produced by the streaming machine."""

    def __init__(self) -> None:
        self.ops: list[_GatewayOp] = []
        self._op_recorded = asyncio.Event()

    def _record(self, op: _GatewayOp) -> None:
        self.ops.append(op)
        self._op_recorded.set()

    async def send(
        self,
        _client: object,
        _room_id: str,
        content: dict[str, Any],
    ) -> DeliveredMatrixEvent:
        self._record(_GatewayOp(kind="send", content=dict(content), display_text=content["body"]))
        return DeliveredMatrixEvent(event_id="$stream_1", content_sent=dict(content))

    async def edit(
        self,
        _client: object,
        _room_id: str,
        event_id: str,
        new_content: dict[str, Any],
        new_text: str,
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        self._record(_GatewayOp(kind="edit", content=dict(new_content), display_text=new_text, event_id=event_id))
        return DeliveredMatrixEvent(event_id=f"$edit_{len(self.ops)}", content_sent=dict(new_content))

    def hooks(self) -> ReplyStreamHooks:
        """Return reply hooks whose create and terminal update reach this seam too."""
        return FakeReplyRecords(send=self.send).hooks()

    async def wait_for_ops(self, count: int) -> None:
        """Wait until the streaming machine has delivered `count` calls."""
        async with asyncio.timeout(30):
            while len(self.ops) < count:
                self._op_recorded.clear()
                await self._op_recorded.wait()


@pytest.fixture
def config() -> Config:
    """Minimal bound config for direct streaming tests."""
    return bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="HelperAgent", rooms=["!test:localhost"])},
            teams={},
            room_models={},
            models={"default": ModelConfig(provider="ollama", id="test-model")},
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(Path(tempfile.mkdtemp())),
    )


@pytest.fixture
def fake_clock() -> Iterator[None]:
    """Advance time 10s per call so every throttle window is open."""
    ticks = itertools.count(1_000_000.0, 10.0)
    with patch("mindroom.streaming.time.time", side_effect=lambda: next(ticks)):
        yield


async def _run_stream(
    config: Config,
    response_stream: AsyncIterator[object],
    *,
    hooks: ReplyStreamHooks | None = None,
    visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None,
    placeholder_ready: Callable[[], Awaitable[bool]] | None = None,
) -> StreamCompletion:
    return await send_streaming_response(
        provenance=UNRESTRICTED_OUTPUT,
        client=make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        response_stream=response_stream,
        visible_progress_callback=visible_progress_callback,
        placeholder_ready=placeholder_ready,
        **(hooks if hooks is not None else reply_hooks()),
    )


@pytest.mark.asyncio
async def test_lifecycle_suspension_escapes_stream_delivery_unchanged(config: Config) -> None:
    """A native approval pause belongs to the response lifecycle, not stream error finalization."""
    suspension = StreamingLifecycleSuspensionError("paused")

    async def suspended_stream() -> AsyncIterator[object]:
        raise suspension
        yield  # pragma: no cover

    with pytest.raises(StreamingLifecycleSuspensionError) as raised:
        await _run_stream(config, suspended_stream())

    assert raised.value is suspension


@pytest.mark.asyncio
async def test_a_refused_flush_before_an_approval_pause_cannot_show_the_pause(config: Config) -> None:
    """A pause whose unsent progress Matrix refuses fails the stream as a pause that could not be shown."""
    suspension = StreamingLifecycleSuspensionError("paused")
    gateway = _FakeGateway()

    async def suspended_stream() -> AsyncIterator[object]:
        yield TextDelta("I checked the input.")
        await gateway.wait_for_ops(1)
        yield TextDelta(" Then more.")
        raise suspension

    async def refuse_edit(*_args: object, **_kwargs: object) -> None:
        return None

    with (
        patch("mindroom.streaming.edit_message_result", new=refuse_edit),
        pytest.raises(PausePresentationError),
    ):
        await _run_stream(config, suspended_stream(), hooks=gateway.hooks())

    assert suspension.presentation is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
@pytest.mark.parametrize("ending", ["finished", "paused"])
async def test_a_progress_edit_that_fails_while_the_stream_stops_leaves_the_ending_to_the_stream(
    config: Config,
    ending: str,
) -> None:
    """A progress edit that fails while the stream stops its delivery does not fail the stream by itself.

    A finished stream's terminal update then carries the whole reply. A stream pausing for approval still fails as a
    pause that could not be shown, because its own flush of the unsent progress fails too.
    """
    suspension = StreamingLifecycleSuspensionError("paused")
    gateway = _FakeGateway()
    edit_started = asyncio.Event()

    async def refuse_once_the_stream_stops(*_args: object, **_kwargs: object) -> None:
        edit_started.set()
        pump = get_worker_progress_pump()
        assert pump is not None
        # Stopping the stream sets the pump's shutdown first, so the edit fails while the stream stops its delivery.
        # That shutdown is a threading event, which cannot be awaited.
        async with asyncio.timeout(5):
            while not pump.shutdown.is_set():  # noqa: ASYNC110
                await asyncio.sleep(0)

    async def stream() -> AsyncIterator[object]:
        yield TextDelta("I checked the input.")
        await gateway.wait_for_ops(1)
        yield TextDelta(" Then more.")
        await edit_started.wait()
        if ending == "paused":
            raise suspension

    with patch("mindroom.streaming.edit_message_result", new=refuse_once_the_stream_stops):
        if ending == "paused":
            with pytest.raises(PausePresentationError, match="Stream suspension presentation delivery failed"):
                await _run_stream(config, stream(), hooks=gateway.hooks())
        else:
            outcome = await _run_stream(config, stream(), hooks=gateway.hooks())

    if ending == "paused":
        assert [op.kind for op in gateway.ops] == ["send"]
        assert suspension.presentation is None
        return
    assert [op.kind for op in gateway.ops] == ["send"]
    assert outcome.span.text == "I checked the input. Then more."
    assert outcome.acknowledged_body == "I checked the input."


@pytest.mark.asyncio
async def test_a_progress_drain_failure_seen_only_as_the_stream_stops_fails_the_stream(config: Config) -> None:
    """A worker-progress failure that lands after the last chunk still fails the stream, which writes no ending."""
    gateway = _FakeGateway()

    async def no_chunks() -> AsyncIterator[object]:
        return
        yield  # pragma: no cover

    async def finish_once_the_drain_failed(
        _response_stream: AsyncIterator[object],
        _streaming: _StreamingResponse,
        progress_task: asyncio.Task[None] | None,
        _delivery_task: asyncio.Task[None] | None,
        _delivery_queue: asyncio.Queue[object | None],
        _placeholder_ready: Callable[[], Awaitable[bool]] | None,
    ) -> None:
        pump = get_worker_progress_pump()
        assert pump is not None
        assert progress_task is not None
        pump.queue.put_nowait(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="cold_start",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=2.0,
                ),
            ),
        )
        await asyncio.wait({progress_task})

    with (
        patch("mindroom.streaming._consume_stream_with_progress_supervision", new=finish_once_the_drain_failed),
        patch(
            "mindroom.streaming_warmup.WorkerWarmupState.apply_event",
            side_effect=RuntimeError("worker progress broke"),
        ),
        pytest.raises(StreamingDeliveryError, match="worker progress broke"),
    ):
        await _run_stream(config, no_chunks(), hooks=gateway.hooks())

    assert gateway.ops == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_lifecycle_suspension_captures_last_committed_presentation(config: Config) -> None:
    """Approval handoff retains exactly the ordered body and trace that reached Matrix."""
    suspension = StreamingLifecycleSuspensionError("paused")
    gateway = _FakeGateway()

    async def suspended_stream() -> AsyncIterator[object]:
        yield TextDelta("I checked the input.")
        await gateway.wait_for_ops(1)
        yield ToolStarted(
            call=ToolExecution(
                tool_call_id="call-1",
                tool_name="inspect",
                tool_args={"path": "report.txt"},
            ).call,
        )
        await gateway.wait_for_ops(2)
        raise suspension

    with (
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(StreamingLifecycleSuspensionError) as raised,
    ):
        await _run_stream(config, suspended_stream(), hooks=gateway.hooks())

    assert raised.value is suspension
    assert raised.value.presentation is not None
    assert raised.value.presentation.response_text == "I checked the input.\n\n🔧 `inspect` [1] ⏳"
    assert len(raised.value.presentation.tool_trace) == 1
    trace = raised.value.presentation.tool_trace[0]
    assert trace.type == "tool_call_started"
    assert trace.tool_name == "inspect"
    assert trace.args_preview == "path=report.txt"
    assert trace.tool_call_id == "call-1"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_lifecycle_suspension_captures_committed_structured_state(config: Config) -> None:
    """Team continuation state is committed atomically with the body it can reproduce."""
    suspension = StreamingLifecycleSuspensionError("paused")
    gateway = _FakeGateway()
    state = {
        "kind": "team",
        "display_names": ["GeneralAgent"],
        "members": {"GeneralAgent": "Before."},
        "consensus": "",
    }

    async def suspended_stream() -> AsyncIterator[object]:
        yield StructuredStreamChunk(
            content="🤝 **Team Response** (GeneralAgent):\n\n**GeneralAgent**: Before.",
            presentation_state=state,
        )
        await gateway.wait_for_ops(1)
        raise suspension

    with (
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(StreamingLifecycleSuspensionError) as raised,
    ):
        await _run_stream(config, suspended_stream(), hooks=gateway.hooks())

    assert raised.value.presentation is not None
    assert raised.value.presentation.state == state


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_placeholder_progressive_edits_and_final_tool_trace(config: Config) -> None:
    """A scripted stream produces placeholder → progressive edits → final tool trace."""
    gateway = _FakeGateway()

    async def scripted_stream() -> AsyncIterator[object]:
        yield TextDelta("")
        await gateway.wait_for_ops(1)
        yield "Hello"
        await gateway.wait_for_ops(2)
        yield ToolStarted(
            call=ToolExecution(
                tool_call_id="call-search_web",
                tool_name="search_web",
                tool_args={"q": "mindroom"},
            ).call,
        )
        await gateway.wait_for_ops(3)
        yield ToolCompleted(
            call=ToolExecution(
                tool_call_id="call-search_web",
                tool_name="search_web",
                tool_args={"q": "mindroom"},
                result="ok",
            ).call,
        )
        await gateway.wait_for_ops(4)
        yield " Done."
        await gateway.wait_for_ops(5)

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        outcome = await _run_stream(config, scripted_stream(), hooks=gateway.hooks())

    kinds = [op.kind for op in gateway.ops]
    assert kinds == ["send", "edit", "edit", "edit", "edit"]

    placeholder, first_text, tool_started, tool_completed, more_text = gateway.ops
    assert placeholder.content["body"] == _PROGRESS_PLACEHOLDER
    assert placeholder.content["msgtype"] == "m.notice"
    assert placeholder.content[STREAM_STATUS_KEY] == STREAM_STATUS_PENDING

    assert first_text.display_text == "Hello"
    assert first_text.content["msgtype"] == "m.notice"
    assert first_text.content[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING

    assert tool_started.display_text.startswith("Hello")
    assert "🔧 `search_web` [1] ⏳" in tool_started.display_text
    started_trace = tool_started.content[_TOOL_TRACE_KEY]["events"]
    assert [event["type"] for event in started_trace] == ["tool_call_started"]

    assert "🔧 `search_web` [1] ⏳" not in tool_completed.display_text
    assert "🔧 `search_web` [1]" in tool_completed.display_text
    completed_trace = tool_completed.content[_TOOL_TRACE_KEY]["events"]
    assert [event["type"] for event in completed_trace] == ["tool_call_completed"]
    assert completed_trace[0]["tool_name"] == "search_web"

    assert more_text.display_text.endswith("Done.")
    assert more_text.content["msgtype"] == "m.notice"
    assert more_text.content[_TOOL_TRACE_KEY]["events"] == completed_trace
    assert outcome.acknowledged_visible_state == "visible_body"
    assert outcome.event_id == "$stream_1"
    assert outcome.span.text == more_text.display_text


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
@pytest.mark.parametrize("approved", [True, False])
async def test_deferred_placeholder_appears_once_approved(config: Config, *, approved: bool) -> None:
    """A gated reply shows the progress placeholder when approved, before any text, and nothing when declined."""
    gateway = _FakeGateway()
    decided = asyncio.Event()
    checked = asyncio.Event()

    async def placeholder_ready() -> bool:
        await decided.wait()
        checked.set()
        return approved

    async def gated_stream() -> AsyncIterator[object]:
        decided.set()
        await checked.wait()
        if approved:
            await gateway.wait_for_ops(1)
            yield "Hello"

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        outcome = await _run_stream(config, gated_stream(), placeholder_ready=placeholder_ready, hooks=gateway.hooks())

    if not approved:
        assert gateway.ops == []
        assert outcome.event_id is None
        return
    placeholder, *edits = gateway.ops
    assert placeholder.kind == "send"
    assert placeholder.content["body"] == _PROGRESS_PLACEHOLDER
    assert placeholder.content[STREAM_STATUS_KEY] == STREAM_STATUS_PENDING
    assert [op.kind for op in edits] == ["edit"] * len(edits)
    assert edits[-1].display_text == "Hello"
    assert edits[-1].content[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert outcome.event_id == "$stream_1"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
@pytest.mark.parametrize("accepted", [True, False])
async def test_visible_progress_waits_for_matrix_acknowledgement(config: Config, *, accepted: bool) -> None:
    """Only acknowledged text and the tool trace it was sent with reach observers, never buffered updates."""
    visible: list[str] = []
    traces: list[tuple[ToolTraceEntry, ...]] = []

    def note_progress(body: str, tool_trace: Sequence[ToolTraceEntry]) -> None:
        visible.append(body)
        traces.append(tuple(tool_trace))

    entered = asyncio.Event()
    release = asyncio.Event()
    gateway = _FakeGateway()

    async def delayed_send(
        client: object,
        room_id: str,
        content: dict[str, Any],
    ) -> DeliveredMatrixEvent | None:
        entered.set()
        await release.wait()
        if not accepted:
            return None
        return await gateway.send(client, room_id, content)

    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        visible_progress_callback=note_progress,
        **FakeReplyRecords(send=delayed_send).hooks(),
    )
    sent_entry = ToolTraceEntry("tool_call_started", "read_file", args_preview="private path")
    streaming.tool_trace = [sent_entry]
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
    delivery = asyncio.create_task(push_stream_chunk(streaming, "Published reply", client))
    try:
        await entered.wait()
        assert visible == []
        streaming.accumulated_text += " buffered later"
        streaming.tool_trace.append(ToolTraceEntry("tool_call_started", "shell", args_preview="buffered"))
        release.set()
        if accepted:
            await delivery
        else:
            with pytest.raises(RuntimeError, match="Failed to send initial streaming message"):
                await delivery
    finally:
        release.set()
        if not delivery.done():
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)
    assert visible == (["Published reply"] if accepted else [])
    assert traces == ([(sent_entry,)] if accepted else [])
    if accepted:
        assert visible == [gateway.ops[0].content["body"]]


def test_a_trace_that_only_gained_a_calls_failure_still_differs() -> None:
    """The reply's records keep which call failed, so a trace that only gained the flag is not yet committed."""
    finished = ToolTraceEntry("tool_call_completed", "fetch", result_preview="HTTP 500")
    failed = ToolTraceEntry("tool_call_completed", "fetch", result_preview="HTTP 500", is_error=True)

    assert not _tool_traces_match([finished], [failed])


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_stream_driver_publishes_only_visible_text_to_progress_callback(config: Config) -> None:
    """The stream driver forwards acknowledged text with the tool trace it was sent with."""
    visible: list[str] = []
    traces: list[tuple[ToolTraceEntry, ...]] = []
    published = asyncio.Event()
    gateway = _FakeGateway()

    def note_progress(text: str, tool_trace: Sequence[ToolTraceEntry]) -> None:
        visible.append(text)
        traces.append(tuple(tool_trace))
        published.set()

    async def stream() -> AsyncIterator[object]:
        yield StructuredStreamChunk(
            content="I found the file.\n🔧 `read_file` [1] ⏳",
            tool_trace=[ToolTraceEntry("tool_call_started", "read_file", args_preview="private path")],
        )
        await published.wait()

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        await _run_stream(config, stream(), visible_progress_callback=note_progress, hooks=gateway.hooks())
    assert visible
    assert "I found the file" in visible[0]
    assert "read_file" in visible[0]
    # Arguments travel only as trace data, which the mid-turn judge renders as tags.
    assert "private path" not in "\n".join(visible)
    assert traces[0] == (ToolTraceEntry("tool_call_started", "read_file", args_preview="private path"),)


@pytest.mark.asyncio
async def test_hidden_tool_calls_publish_no_trace_to_progress_callback(config: Config) -> None:
    """Hidden tool calls leave no markers, so marker-shaped agent text must not meet their trace."""
    traces: list[tuple[ToolTraceEntry, ...]] = []
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        visible_progress_callback=lambda _body, trace: traces.append(tuple(trace)),
        show_tool_calls=False,
        **_FakeGateway().hooks(),
    )
    streaming.tool_trace = [ToolTraceEntry("tool_call_started", "shell", args_preview="private")]
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
    await push_stream_chunk(streaming, "Example:\n\n🔧 `shell` [1]", client)
    assert traces == [()]


@pytest.mark.asyncio
@pytest.mark.parametrize("room_cached", [False, True])
async def test_streaming_mentions_fail_closed_without_a_complete_roster(config: Config, *, room_cached: bool) -> None:
    """A progress write must not expand absent aliases after sliding-sync invalidation or without a room."""
    config.agents["hidden"] = AgentConfig(display_name="Hidden Agent")
    paths = runtime_paths_for(config)
    persist_entity_accounts(config, paths)
    target = MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True)
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
    client.rooms = {}
    if room_cached:
        room = nio.MatrixRoom(target.room_id, client.user_id)
        room.add_member(client.user_id, None, None)
        client.rooms[target.room_id] = room
    gateway = _FakeGateway()
    stream = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=target,
        config=config,
        runtime_paths=paths,
        **gateway.hooks(),
    )
    stream.accumulated_text = "@helper can ask @hidden now."
    assert await stream._send_or_edit_message(client)
    [op] = gateway.ops
    assert "@hidden" in op.content["body"]
    assert "@mindroom_hidden:localhost" not in op.content["formatted_body"]
    assert op.content.get("m.mentions", {}).get("user_ids", []) == ([client.user_id] if room_cached else [])


@pytest.mark.asyncio
async def test_nonterminal_delivery_formats_off_event_loop_thread(config: Config) -> None:
    """Markdown and mention formatting should not block the stream owner's event loop."""
    delivered_content: dict[str, Any] = {}

    async def fake_send(
        _client: object,
        _room_id: str,
        content: dict[str, Any],
    ) -> DeliveredMatrixEvent:
        delivered_content.update(content)
        return DeliveredMatrixEvent(event_id="$stream_1", content_sent=dict(content))

    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **FakeReplyRecords(send=fake_send).hooks(),
    )

    loop_thread_id = threading.get_ident()
    format_thread_ids: list[int] = []
    original_format = format_message_with_mentions

    def recording_format(
        config: Config,
        runtime_paths: object,
        text: str,
        thread_event_id: str | None = None,
        reply_to_event_id: str | None = None,
        latest_thread_event_id: str | None = None,
        tool_trace: list[ToolTraceEntry] | None = None,
        extra_content: dict[str, object] | None = None,
        *,
        markdown_renderer: Callable[[str], str] | None = None,
        allowed_entity_names: Collection[str] | None = None,
    ) -> dict[str, Any]:
        format_thread_ids.append(threading.get_ident())
        return original_format(
            config,
            runtime_paths,
            text,
            thread_event_id=thread_event_id,
            reply_to_event_id=reply_to_event_id,
            latest_thread_event_id=latest_thread_event_id,
            tool_trace=tool_trace,
            extra_content=extra_content,
            markdown_renderer=markdown_renderer,
            allowed_entity_names=allowed_entity_names,
        )

    streaming.accumulated_text = "Hello **world**"
    with patch("mindroom.streaming.format_message_with_mentions", new=recording_format):
        sent = await streaming._send_or_edit_message(
            make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
        )

    assert sent is True
    assert format_thread_ids
    assert all(thread_id != loop_thread_id for thread_id in format_thread_ids)
    assert delivered_content["body"] == "Hello **world**"
    assert "<strong>world</strong>" in delivered_content["formatted_body"]


@pytest.mark.asyncio
async def test_stream_reuses_markdown_without_reusing_delivery_metadata(config: Config) -> None:
    """Status/trace updates reuse HTML within a turn, while separate turns render independently."""
    with patch.object(
        message_builder._MARKDOWN_RENDERER,
        "render",
        wraps=message_builder._MARKDOWN_RENDERER.render,
    ) as render:
        for _ in range(2):
            gateway = _FakeGateway()
            streaming = _StreamingResponse(
                provenance=UNRESTRICTED_OUTPUT,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=config,
                runtime_paths=runtime_paths_for(config),
                **gateway.hooks(),
            )
            streaming.accumulated_text = "Hello **world**"
            client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
            with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
                await streaming._send_or_edit_message(client)
                streaming.tool_trace.append(ToolTraceEntry(type="tool_call_started", tool_name="search"))
                await streaming._send_or_edit_message(client)

            assert [op.content[STREAM_STATUS_KEY] for op in gateway.ops] == ["pending", "streaming"]
            assert [op.content["msgtype"] for op in gateway.ops] == ["m.notice", "m.notice"]
            assert all(op.content["formatted_body"] == "<p>Hello <strong>world</strong></p>\n" for op in gateway.ops)
            assert _TOOL_TRACE_KEY not in gateway.ops[0].content
            assert gateway.ops[1].content[_TOOL_TRACE_KEY]["events"][0]["tool_name"] == "search"

    assert render.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "name", "second_marker", "replaces_text", "full_render"),
    [
        pytest.param("", "read_file", "🔧 `search-2` [2] ⏳", False, False, id="canonical-calls-only"),
        pytest.param("Checking.\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, False, id="canonical-intro"),
        pytest.param("[1]: https://example.org\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="reference"),
        pytest.param("```text\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="open-fence"),
        pytest.param("<div>Inside HTML\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="mixed-html"),
        pytest.param("Ask @helper.\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="mention"),
        pytest.param("Status **update**.\n\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="mixed-markdown"),
        pytest.param("Checking.\r\n\r\n", "read_file", "🔧 `search-2` [2] ⏳", False, True, id="crlf"),
        pytest.param("", "read<&", "🔧 `search-2` [2] ⏳", False, True, id="noncanonical-name"),
        pytest.param("", "read_file", "🔧 `search-2` [02] ⏳", False, True, id="noncanonical-label"),
        pytest.param("", "read_file", "🔧 `search-2` [2]", False, True, id="pending-mismatch"),
        pytest.param("", "read_file", "🔧 `search-2` [2] ⏳\n\nDone.", False, True, id="trailing-prose"),
        pytest.param("Checking.\n\n", "read_file", "🔧 `search-2` [2] ⏳", True, True, id="replacement"),
    ],
)
async def test_stream_marker_markdown_preserves_full_render(
    config: Config,
    prefix: str,
    name: str,
    second_marker: str,
    *,
    replaces_text: bool,
    full_render: bool,
) -> None:
    """Only exact ordered marker paragraphs can avoid rendering the complete Markdown document."""
    paths = runtime_paths_for(config)
    stream = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=paths,
        replaces_text=replaces_text,
        **reply_hooks(),
    )
    stream.accumulated_text = f"{prefix}🔧 `{name}` [1]\n\n{second_marker}"
    stream.tool_trace = [
        ToolTraceEntry(type="tool_call_completed", tool_name=name, result_preview="ok"),
        ToolTraceEntry(type="tool_call_started", tool_name="search-2"),
    ]

    with patch.object(stream, "_render_markdown", wraps=stream._render_markdown) as render:
        prepared = await stream._prepare_delivery_async(allow_empty_progress=False)

    assert prepared is not None
    legacy = format_message_with_mentions(config, paths, prepared.display_text, tool_trace=stream.tool_trace)
    assert prepared.content["body"] == legacy["body"]
    assert prepared.content["formatted_body"] == legacy["formatted_body"]
    assert prepared.content[_TOOL_TRACE_KEY] == legacy[_TOOL_TRACE_KEY]
    assert prepared.content.get("m.mentions") == legacy.get("m.mentions")
    if full_render:
        render.assert_called_once()
        assert second_marker in render.call_args.args[0]
    elif prefix:
        render.assert_called_once_with(prefix.rstrip("\n"))
    else:
        render.assert_not_called()


@pytest.mark.asyncio
async def test_marker_progress_checks_oversized_cooldown_after_rendering(config: Config) -> None:
    """Marker formatting must not move the gate or block a forced or now-small edit."""
    gateway = _FakeGateway()
    stream = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$request", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        event_id="$marker_reply",
        **gateway.hooks(),
    )
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
    markers = "\n\n".join(f"🔧 `inspect` [{i}]" for i in range(1, 25))
    stream.tool_trace = [
        ToolTraceEntry(type="tool_call_completed", tool_name="inspect", result_preview="x" * 1400) for _ in range(24)
    ]
    now = 100.0
    key = (stream.room_id, "$marker_reply")
    prepare = streaming_mod._prepare_delivery_from_snapshot

    def prepare_across_expiry(
        snapshot: streaming_mod._StreamingDeliverySnapshot,
    ) -> streaming_mod._PreparedStreamingDelivery:
        nonlocal now
        prepared = prepare(snapshot)
        now = _oversized_nonterminal_streaming_edit_next_allowed_at[key]
        return prepared

    with (
        patch("mindroom.matrix.large_messages.monotonic", side_effect=lambda: now),
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
    ):
        stream.accumulated_text = f"Checking.\n\n{markers}"
        assert await stream._send_or_edit_message(client)
        deadline = _oversized_nonterminal_streaming_edit_next_allowed_at[key]
        now = deadline - 0.01

        stream.accumulated_text = f"Waiting.\n\n{markers}"
        capture = asyncio.get_running_loop().create_future()
        assert await stream._send_or_edit_message(client, capture_completions=(capture,))
        assert capture.done()
        assert capture.result() is None
        assert len(gateway.ops) == 1

        stream.accumulated_text = f"Paused.\n\n{markers}"
        assert await stream._send_or_edit_message(client, force_nonterminal_delivery=True)
        assert _oversized_nonterminal_streaming_edit_next_allowed_at[key] == deadline

        stream.accumulated_text = f"Resumed.\n\n{markers}"
        with patch.object(streaming_mod, "_prepare_delivery_from_snapshot", new=prepare_across_expiry):
            assert await stream._send_or_edit_message(client)
        assert _oversized_nonterminal_streaming_edit_next_allowed_at[key] > now

        stream.accumulated_text = "Short replacement."
        stream.tool_trace = []
        assert await stream._send_or_edit_message(client)

    assert [op.content["body"].split("\n", 1)[0] for op in gateway.ops] == [
        "Checking.",
        "Paused.",
        "Resumed.",
        "Short replacement.",
    ]
    assert stream.completion().acknowledged_body == "Short replacement."


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["text", "mention_config"])
async def test_stream_rerenders_changed_markdown(config: Config, change: str) -> None:
    """Reuse must not retain old text or old mention display names after config changes."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = "Hello @helper "
    initial = await streaming._prepare_delivery_async(allow_empty_progress=False)
    assert initial is not None
    assert "@HelperAgent</a>" in initial.content["formatted_body"]

    if change == "text":
        streaming.accumulated_text = "Goodbye **world**"
        expected_html = "<p>Goodbye <strong>world</strong></p>\n"
    else:
        config.agents["helper"].display_name = "UpdatedHelper"
        expected_html = '<p>Hello <a href="https://matrix.to/#/@mindroom_helper:localhost">@UpdatedHelper</a></p>\n'
    final = await streaming._prepare_delivery_async(allow_empty_progress=False)
    assert final is not None
    assert final.content["formatted_body"] == expected_html
    assert initial.content[STREAM_STATUS_KEY] == "pending"
    assert final.content[STREAM_STATUS_KEY] == "pending"


@pytest.mark.asyncio
async def test_placeholder_ack_waits_for_answer_ack_before_marking_substantive(config: Config) -> None:
    """Substantive timing must describe the acknowledged payload, not newer buffered text."""
    timing = DispatchPipelineTiming(source_event_id="$request", room_id="!test:localhost")
    delivered_bodies: list[str] = []

    async def fake_send(
        _client: object,
        _room_id: str,
        content: dict[str, Any],
    ) -> DeliveredMatrixEvent:
        delivered_bodies.append(content["body"])
        streaming.accumulated_text = "Answer buffered while the placeholder is in flight"
        return DeliveredMatrixEvent(event_id="$placeholder", content_sent=dict(content))

    async def fake_edit(
        _client: object,
        _room_id: str,
        _event_id: str,
        new_content: dict[str, Any],
        _new_text: str,
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        delivered_bodies.append(new_content["body"])
        return DeliveredMatrixEvent(event_id="$answer-edit", content_sent=dict(new_content))

    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        pipeline_timing=timing,
        **FakeReplyRecords(send=fake_send).hooks(),
    )
    with patch("mindroom.streaming.edit_message_result", new=fake_edit):
        placeholder_sent = await streaming._send_or_edit_message(
            make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
            allow_empty_progress=True,
        )
        assert placeholder_sent is True
        assert delivered_bodies == [_PROGRESS_PLACEHOLDER]
        assert timing.metadata["first_visible_kind"] == "placeholder"
        assert "first_substantive_reply" not in timing.marks
        assert "first_substantive_kind" not in timing.metadata

        answer_sent = await streaming._send_or_edit_message(
            make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
        )

    assert answer_sent is True
    assert delivered_bodies == [
        _PROGRESS_PLACEHOLDER,
        "Answer buffered while the placeholder is in flight",
    ]
    assert "first_substantive_reply" in timing.marks
    assert timing.metadata["first_visible_kind"] == "placeholder"
    assert timing.metadata["first_substantive_kind"] == "stream_update"


def test_delivery_snapshot_isolates_tool_trace(config: Config) -> None:
    """Snapshot formatting should not observe later live tool-trace mutations."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = "Hello"
    steps = ["inspect"]
    call = ReportedCall("call-1", "call_tool", {"name": "search", "arguments": {"steps": steps}})
    streaming.tool_trace = [ToolTraceEntry("tool_call_started", "call_tool", args_preview="inspect", call=call)]
    streaming.presentation_state = {"steps": steps}

    snapshot = streaming._delivery_snapshot(
        allow_empty_progress=False,
    )

    assert snapshot is not None
    streaming.tool_trace[0].type = "tool_call_completed"
    streaming.tool_trace[0].result_preview = "done"
    streaming.tool_trace.append(ToolTraceEntry(type="tool_call_started", tool_name="other"))
    steps.append("source only")

    assert isinstance(snapshot.span.tool_trace, tuple)
    assert len(snapshot.span.tool_trace) == 1
    assert snapshot.span.tool_trace[0].type == "tool_call_started"
    assert snapshot.span.tool_trace[0].result_preview is None
    assert snapshot.span.tool_trace[0].public_previews() == ("inspect", None)
    captured_call = snapshot.span.tool_trace[0].call
    assert captured_call is not None
    assert captured_call.tool_args is not None
    captured_steps = captured_call.tool_args["arguments"]["steps"]
    assert captured_steps == ["inspect"]
    assert snapshot.span.team_state == {"steps": ["inspect"]}
    captured_steps.append("capture only")
    assert snapshot.span.team_state == {"steps": ["inspect", "capture only"]}
    assert steps == ["inspect", "source only"]


def test_delivery_preparation_builds_thread_relation_only_for_initial_send(config: Config) -> None:
    """Edit payloads must not put dead thread or reply relations in m.new_content."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$reply"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = "Hello"
    streaming.latest_thread_event_id = "$latest"
    initial_snapshot = streaming._delivery_snapshot(
        allow_empty_progress=False,
    )
    assert initial_snapshot is not None

    streaming.event_id = "$stream"
    edit_snapshot = streaming._delivery_snapshot(
        allow_empty_progress=False,
    )
    assert edit_snapshot is not None

    formatting_kwargs: list[dict[str, object]] = []

    def recording_format(**kwargs: object) -> dict[str, str]:
        formatting_kwargs.append(kwargs)
        return {
            "msgtype": "m.text",
            "body": "Hello",
            "format": "org.matrix.custom.html",
            "formatted_body": "Hello",
        }

    with patch("mindroom.streaming.format_message_with_mentions", new=recording_format):
        streaming_mod._prepare_delivery_from_snapshot(initial_snapshot)
        streaming_mod._prepare_delivery_from_snapshot(edit_snapshot)

    initial_kwargs, edit_kwargs = formatting_kwargs
    assert initial_kwargs["thread_event_id"] == "$thread"
    assert initial_kwargs["reply_to_event_id"] == "$reply"
    assert initial_kwargs["latest_thread_event_id"] == "$latest"
    assert edit_kwargs["thread_event_id"] is None
    assert edit_kwargs["reply_to_event_id"] is None
    assert edit_kwargs["latest_thread_event_id"] is None


def test_streaming_edits_hide_an_interactive_block_until_it_closes(config: Config) -> None:
    """A question block still arriving is raw JSON, so edits show the text before it until the block closes."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$reply"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )

    def display_text() -> str:
        snapshot = streaming._delivery_snapshot(allow_empty_progress=False)
        assert snapshot is not None
        return streaming_mod._prepare_delivery_from_snapshot(snapshot).display_text

    streaming.accumulated_text = 'Two things need you.\n\n```interactive\n{"question": "What next?", "options": ['
    assert display_text() == "Two things need you."
    streaming.accumulated_text += '{"emoji": "📊", "label": "Pull the numbers", "value": "numbers"}]}\n```'
    shown = display_text()
    assert "What next?" in shown
    assert "Pull the numbers" in shown
    assert "```" not in shown


def test_progress_with_only_an_unfinished_interactive_block_shows_placeholder(config: Config) -> None:
    """An unfinished block without any preceding text shows the placeholder without a warning."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$reply"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = '```interactive\n{"question": "What next?"'
    progress = streaming._delivery_snapshot(allow_empty_progress=False)
    assert progress is not None
    with patch.object(interactive.logger, "warning") as warning:
        in_progress = streaming_mod._prepare_delivery_from_snapshot(progress)
    warning.assert_not_called()
    assert in_progress.display_text == "Thinking..."
    assert in_progress.committed_state.visible_body_state == "placeholder_only"
    assert [segment.text for segment in in_progress.presentation.segments] == [""]


@pytest.mark.parametrize(
    ("streamed", "shown_user_id"),
    [
        # Still arriving: the cut ID would pill a different user, @grace:matrix.
        ("Next item, @grace:matrix.", None),
        ("Next item, @grace:matrix.localhost ", "@grace:matrix.localhost"),
    ],
)
def test_streaming_edits_hide_a_mention_still_arriving(
    config: Config,
    streamed: str,
    shown_user_id: str | None,
) -> None:
    """An edit leaves out a trailing mention until it is complete, so it never pills a prefix of the ID."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$reply"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = streamed
    snapshot = streaming._delivery_snapshot(allow_empty_progress=False)
    assert snapshot is not None

    content = streaming_mod._prepare_delivery_from_snapshot(snapshot).content

    assert "Next item," in content["body"]
    assert content.get("m.mentions", {}).get("user_ids", []) == ([shown_user_id] if shown_user_id else [])
    if shown_user_id is None:
        assert "matrix.to/#/@grace" not in content["formatted_body"]
    else:
        assert f'href="https://matrix.to/#/{shown_user_id}"' in content["formatted_body"]


_PICK_BLOCK_JSON = '{"question": "Pick one", "options": [{"emoji": "✅", "label": "Yes", "value": "yes"}]}'


@pytest.mark.parametrize(
    "streamed",
    [
        # An introduction on the opening fence line, then a second block still arriving.
        f'Please choose: ```interactive\n{_PICK_BLOCK_JSON}\n```\n\n```interactive\n{{"question": "Second',
        # A four-backtick opener closed by three backticks, which the parser accepts.
        f"Before.\n````interactive\n{_PICK_BLOCK_JSON}\n```",
    ],
)
def test_in_progress_edits_render_every_complete_interactive_block(config: Config, streamed: str) -> None:
    """Edits show each block the parser accepts as its question and keep a block still arriving hidden."""
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$reply"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.accumulated_text = streamed
    snapshot = streaming._delivery_snapshot(allow_empty_progress=False)
    assert snapshot is not None

    shown = streaming_mod._prepare_delivery_from_snapshot(snapshot).display_text

    assert "Pick one" in shown
    assert "Second" not in shown
    assert "```" not in shown


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
@pytest.mark.parametrize("terminal", ["restart", "user_stop", "error"])
@pytest.mark.parametrize("existing", [False, True])
async def test_a_stream_cut_short_writes_no_ending_of_its_own(
    config: Config,
    terminal: str,
    existing: bool,
) -> None:
    """A stopped or failed stream writes nothing, whether or not it may create a response: its span exit ends it."""
    gateway = _FakeGateway()

    async def interrupted_stream() -> AsyncIterator[object]:
        if terminal == "error":
            message = "Provider failed"
            raise RuntimeError(message)
        raise asyncio.CancelledError(_SYNC_RESTART_CANCEL_MSG if terminal == "restart" else USER_STOP_CANCEL_MSG)
        yield  # pragma: no cover

    with (
        capture_logs() as logs,
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(StreamingDeliveryError if terminal == "error" else asyncio.CancelledError) as raised,
    ):
        await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
            target=MessageTarget.resolve("!test:localhost", "$thread", "$source"),
            config=config,
            runtime_paths=runtime_paths_for(config),
            response_stream=interrupted_stream(),
            existing_event_id="$existing" if existing else None,
            adopt_existing_placeholder=existing,
            **gateway.hooks(),
        )

    if terminal == "error":
        assert isinstance(raised.value, StreamingDeliveryError)
        assert str(raised.value.error) == "Provider failed"
        [failure] = [event for event in logs if event["event"] == "Streaming response failed"]
        assert failure["error_type"] == "RuntimeError"
        assert failure["error_frames"]
        assert "exc_info" not in failure
        assert str(raised.value.error) not in repr(failure)
    else:
        assert raised.value.args == (_SYNC_RESTART_CANCEL_MSG if terminal == "restart" else USER_STOP_CANCEL_MSG,)
    assert gateway.ops == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_cancellation_mid_stream_leaves_the_partial_text_without_a_note(config: Config) -> None:
    """A user stop mid-stream leaves what the stream showed: the reply's span exit, not the stream, adds the note."""
    gateway = _FakeGateway()

    async def cancelling_stream() -> AsyncIterator[object]:
        yield "Partial answer"
        await gateway.wait_for_ops(1)
        raise asyncio.CancelledError(USER_STOP_CANCEL_MSG)

    with (
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(asyncio.CancelledError) as exc_info,
    ):
        await _run_stream(config, cancelling_stream(), hooks=gateway.hooks())

    [partial] = gateway.ops
    assert partial.kind == "send"
    assert partial.content["body"] == "Partial answer"
    assert partial.content["msgtype"] == "m.notice"
    assert exc_info.value.args == (USER_STOP_CANCEL_MSG,)


def _progress_edits(
    config: Config,
    records: FakeReplyRecords | None = None,
) -> AbstractAsyncContextManager[ProgressPublisher]:
    return stream_progress_edits(
        make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
        MessageTarget.resolve("!test:localhost", "$thread", "$original_123"),
        config,
        runtime_paths_for(config),
        provenance=UNRESTRICTED_OUTPUT,
        event_id="$waiting",
        show_tool_calls=True,
        **(records if records is not None else FakeReplyRecords()).progress_hooks(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_progress_edits_update_the_existing_reply_and_leave_its_terminal_to_the_owner(config: Config) -> None:
    """Resumed work edits the reply it continues from its restored body, never sending a terminal update."""
    gateway = _FakeGateway()
    pending = "Before approval.\n\n🔧 `inspect` [1] ⏳"
    completed = "Before approval.\n\n🔧 `inspect` [1]"
    started_trace = [ToolTraceEntry(type="tool_call_started", tool_name="inspect", tool_call_id="call-1")]
    completed_trace = [
        ToolTraceEntry(type="tool_call_completed", tool_name="inspect", result_preview="ok", tool_call_id="call-1"),
    ]

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content=pending, tool_trace=started_trace))
            await gateway.wait_for_ops(1)
            await publish(StructuredStreamChunk(content=completed, tool_trace=completed_trace))
            await gateway.wait_for_ops(2)
            await publish(StructuredStreamChunk(content=f"{completed}\n\nAfter approval."))
            await gateway.wait_for_ops(3)

    assert [(op.kind, op.event_id) for op in gateway.ops] == [("edit", "$waiting")] * 3
    assert [op.display_text for op in gateway.ops] == [pending, completed, f"{completed}\n\nAfter approval."]
    assert {op.content[STREAM_STATUS_KEY] for op in gateway.ops} == {STREAM_STATUS_STREAMING}
    assert {op.content["msgtype"] for op in gateway.ops} == {"m.notice"}
    assert [event["type"] for event in gateway.ops[0].content[_TOOL_TRACE_KEY]["events"]] == ["tool_call_started"]
    assert [event["type"] for event in gateway.ops[2].content[_TOOL_TRACE_KEY]["events"]] == ["tool_call_completed"]


@pytest.mark.asyncio
async def test_first_progress_publication_replaces_the_prior_reply_state_at_once(config: Config) -> None:
    """An empty restored body still leaves the previous state immediately instead of waiting on a throttle."""
    gateway = _FakeGateway()

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content=""))

    assert [op.display_text for op in gateway.ops] == [_PROGRESS_PLACEHOLDER]
    assert gateway.ops[0].content[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["", "Answer."], ids=["empty", "visible"])
async def test_trace_only_progress_samples_the_clock_only_for_a_visible_body(config: Config, body: str) -> None:
    """A trace-only refresh with text behaves as a zero-character append; an empty one is not queued."""
    gateway = _FakeGateway()
    trace = [ToolTraceEntry(type="tool_call_started", tool_name="inspect", tool_call_id="call-1")]

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content=body))
            await gateway.wait_for_ops(1)
            with patch("mindroom.streaming.time.time", wraps=time.time) as clock:
                await publish(StructuredStreamChunk(content=body, tool_trace=trace))
            assert clock.call_count == int(bool(body))
            if body:
                await gateway.wait_for_ops(2)

    assert len(gateway.ops) == (2 if body else 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_failed_progress_edit_neither_stops_progress_nor_fails_its_owner(config: Config) -> None:
    """Progress is transport only: an edit Matrix fails is resent in full by the next one, and the owner keeps running."""
    attempts: list[str] = []
    attempted = asyncio.Event()

    async def fail_first_edit(*_args: object, **_kwargs: object) -> DeliveredMatrixEvent | None:
        attempts.append(_args[4])
        attempted.set()
        if len(attempts) == 1:
            return None
        return DeliveredMatrixEvent(event_id="$edit", content_sent={})

    with patch("mindroom.streaming.edit_message_result", new=fail_first_edit):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content="Before."))
            async with asyncio.timeout(5):
                await attempted.wait()
            await publish(StructuredStreamChunk(content="Before. After."))

    assert attempts == ["Before.", "Before. After."]


@pytest.mark.asyncio
async def test_a_failed_progress_edit_is_retried_at_the_update_cadence_not_on_the_next_token(config: Config) -> None:
    """A failed edit restarts the throttle window, so an outage is retried once per interval with the full reply."""
    now = 1_000.0
    edits: list[str] = []

    async def fail_first_edit(
        _client: object,
        _room_id: str,
        _event_id: str,
        new_content: dict[str, Any],
        new_text: str,
        **_kwargs: object,
    ) -> DeliveredMatrixEvent | None:
        edits.append(new_text)
        if len(edits) == 1:
            return None
        return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(new_content))

    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
        config=config,
        runtime_paths=runtime_paths_for(config),
        event_id="$stream_1",
        last_update=float("-inf"),
        update_interval=5.0,
        interval_ramp_seconds=0.0,
        # Only the update interval may open the throttle in this test.
        update_char_threshold=10_000,
        min_update_char_threshold=10_000,
        max_idle=1_000.0,
        **FakeReplyRecords().hooks(),
    )
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")

    with (
        patch("mindroom.streaming.time.time", side_effect=lambda: now),
        patch("mindroom.streaming.edit_message_result", new=fail_first_edit),
    ):
        streaming._append_incremental_text("Checking")
        await streaming._throttled_send(client)
        assert edits == ["Checking"]
        assert streaming.last_update == 1_000.0
        # Nothing was committed, so the text is still owed.
        assert streaming.chars_since_last_update == len("Checking")

        now = 1_002.0
        streaming._append_incremental_text(" the logs")
        await streaming._throttled_send(client)
        assert edits == ["Checking"]

        now = 1_005.0
        await streaming._throttled_send(client)

    assert edits == ["Checking", "Checking the logs"]
    assert streaming.last_update == 1_005.0
    assert streaming.chars_since_last_update == 0


@pytest.mark.asyncio
async def test_progress_tool_boundaries_are_delivered_without_waiting_for_a_later_event(config: Config) -> None:
    """With a frozen clock, tool starts and completions reach the reply at once like ordinary streamed tools."""
    gateway = _FakeGateway()
    started = "Seed. Running the build.\n\n🔧 `build` [1] ⏳"
    completed = "Seed. Running the build.\n\n🔧 `build` [1]"

    with (
        patch("mindroom.streaming.time.time", return_value=1_000.0),
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
    ):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content="Seed."))
            await gateway.wait_for_ops(1)
            await publish(StructuredStreamChunk(content="Seed. Running the build."))
            await publish(
                StructuredStreamChunk(
                    content=started,
                    tool_trace=[ToolTraceEntry(type="tool_call_started", tool_name="build", tool_call_id="call-1")],
                ),
            )
            await gateway.wait_for_ops(2)
            await publish(
                StructuredStreamChunk(
                    content=completed,
                    tool_trace=[ToolTraceEntry(type="tool_call_completed", tool_name="build", tool_call_id="call-1")],
                ),
            )
            await gateway.wait_for_ops(3)

    assert [op.display_text for op in gateway.ops] == ["Seed.", started, completed]


class _BlockingEdit:
    """Hold each progress edit in flight and record whether it finished before its owner."""

    def __init__(self, *, ignore_first_cancel: bool = False) -> None:
        self.started = asyncio.Event()
        self.cancel_seen = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.landed: list[str] = []
        self._ignore_first_cancel = ignore_first_cancel

    async def edit(self, *_args: object, **_kwargs: object) -> DeliveredMatrixEvent | None:
        self.started.set()
        try:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancel_seen.set()
                if not self._ignore_first_cancel:
                    raise
                await self.release.wait()
            self.landed.append("progress")
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})
        finally:
            self.finished.set()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_empty_progress_replacement_preserves_buffered_body(config: Config) -> None:
    """An empty publication does not replace a substantive body waiting behind an in-flight edit."""
    blocked = _BlockingEdit()
    records = FakeReplyRecords()

    with patch("mindroom.streaming.edit_message_result", new=blocked.edit):
        async with _progress_edits(config, records) as publish:
            await publish(StructuredStreamChunk(content="Starting"))
            try:
                await asyncio.wait_for(blocked.started.wait(), timeout=5)
                await publish(StructuredStreamChunk(content="Working"))
                await publish(StructuredStreamChunk(content=""))
            finally:
                blocked.release.set()

    delivered = [write.progress for write in records.writes if write.kind == "progress_delivered"]
    assert [render_body(progress.presentation)[0] for progress in delivered] == ["Starting", "Working"]


@pytest.mark.asyncio
async def test_cancelled_progress_shutdown_waits_for_the_in_flight_edit_to_end(config: Config) -> None:
    """A stop that arrives while progress drains cannot leave an edit in flight past its owner."""
    blocking = _BlockingEdit()
    exiting = asyncio.Event()
    records = FakeReplyRecords()

    async def owner() -> None:
        async with _progress_edits(config, records) as publish:
            await publish(StructuredStreamChunk(content="Before."))
            await blocking.started.wait()
            await publish(StructuredStreamChunk(content="Buffered."))
            exiting.set()

    with patch("mindroom.streaming.edit_message_result", new=blocking.edit):
        task = asyncio.create_task(owner())
        await exiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert blocking.finished.is_set()
        blocking.release.set()

    assert blocking.landed == []
    [write] = records.writes
    assert write.kind == "progress"
    assert render_body(write.progress.presentation)[0] == "Before."


@pytest.mark.asyncio
async def test_progress_shutdown_outlasts_a_delivery_that_ignores_its_drain_deadline(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A progress edit that survives the drain deadline and its cancellation still ends before the owner resumes."""
    monkeypatch.setattr(streaming_mod, "_STREAM_DELIVERY_DRAIN_TIMEOUT_SECONDS", 0.01)
    blocking = _BlockingEdit(ignore_first_cancel=True)

    async def owner() -> None:
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content="Before."))
            await blocking.started.wait()

    with patch("mindroom.streaming.edit_message_result", new=blocking.edit):
        task = asyncio.create_task(owner())
        async with asyncio.timeout(5):
            await blocking.cancel_seen.wait()
        assert not task.done()
        blocking.release.set()
        await task

    assert blocking.finished.is_set()
    assert blocking.landed == ["progress"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
@pytest.mark.parametrize("ending", ["finished", "failed", "paused", "cancelled"])
async def test_a_stream_ends_only_after_a_progress_edit_past_the_drain_deadline_ended(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """However a stream ends, a progress edit in flight past the drain deadline ends before the stream does.

    The reply's next write, its terminal update or its span exit's note, can then never be overtaken by the edit.
    """
    monkeypatch.setattr(streaming_mod, "_STREAM_DELIVERY_DRAIN_TIMEOUT_SECONDS", 0)
    blocking = _BlockingEdit(ignore_first_cancel=True)
    gateway = _FakeGateway()
    suspension = StreamingLifecycleSuspensionError("paused")

    async def stream() -> AsyncIterator[object]:
        yield TextDelta("Before.")
        await gateway.wait_for_ops(1)
        yield TextDelta(" More.")
        await blocking.started.wait()
        if ending == "failed":
            msg = "model backend disconnected"
            raise RuntimeError(msg)
        if ending == "paused":
            raise suspension
        if ending == "cancelled":
            await asyncio.Event().wait()

    hooks = FakeReplyRecords(send=gateway.send).hooks()
    with patch("mindroom.streaming.edit_message_result", new=blocking.edit):
        stream_task = asyncio.create_task(_run_stream(config, stream(), hooks=hooks))
        try:
            await blocking.started.wait()
            if ending == "cancelled":
                stream_task.cancel()
            # The deadline passed and the stop cancelled the edit, which is still in flight.
            async with asyncio.timeout(5):
                await blocking.cancel_seen.wait()
            for _ in range(50):
                await asyncio.sleep(0)
            assert not stream_task.done()
            assert blocking.landed == []
        finally:
            blocking.release.set()
        [outcome] = await asyncio.gather(stream_task, return_exceptions=True)

    assert blocking.landed == ["progress"]
    expected = {
        "finished": StreamCompletion,
        "failed": StreamingDeliveryError,
        "paused": StreamingLifecycleSuspensionError,
        "cancelled": asyncio.CancelledError,
    }[ending]
    assert isinstance(outcome, expected)
    if ending == "paused":
        assert suspension.presentation is not None
        assert suspension.presentation.response_text == "Before. More."


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_shutdown_while_a_stream_waits_out_a_progress_edit_propagates_once_the_edit_ended(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process shutdown that lands while a finished stream waits out a progress edit cancels the edit and propagates.

    The stream writes no terminal update, and it raises only once the edit can no longer land.
    """
    monkeypatch.setattr(streaming_mod, "_STREAM_DELIVERY_DRAIN_TIMEOUT_SECONDS", 0)
    blocking = _BlockingEdit(ignore_first_cancel=True)
    gateway = _FakeGateway()

    async def stream() -> AsyncIterator[object]:
        yield TextDelta("Before.")
        await gateway.wait_for_ops(1)
        yield TextDelta(" More.")
        await blocking.started.wait()

    with patch("mindroom.streaming.edit_message_result", new=blocking.edit):
        stream_task = asyncio.create_task(_run_stream(config, stream(), hooks=gateway.hooks()))
        try:
            async with asyncio.timeout(5):
                await blocking.cancel_seen.wait()
            request_task_cancel(stream_task, process_shutdown=True)
            with pytest.raises(asyncio.CancelledError):
                await stream_task
            assert blocking.finished.is_set()
        finally:
            blocking.release.set()

    assert blocking.landed == []
    assert [op.kind for op in gateway.ops] == ["send"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_progress_edits_show_worker_warmup_of_the_resumed_tool(config: Config) -> None:
    """A sandbox worker warming up for resumed work reports its progress in the reply like ordinary streaming."""
    gateway = _FakeGateway()

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        async with _progress_edits(config) as publish:
            await publish(StructuredStreamChunk(content="Before."))
            await gateway.wait_for_ops(1)
            pump = get_worker_progress_pump()
            assert pump is not None
            pump.queue.put_nowait(
                WorkerProgressEvent(
                    tool_name="shell",
                    function_name="run",
                    progress=WorkerReadyProgress(
                        phase="cold_start",
                        worker_key="worker-a",
                        backend_name="kubernetes",
                        elapsed_seconds=2.0,
                    ),
                ),
            )
            await gateway.wait_for_ops(2)

    assert get_worker_progress_pump() is None
    assert gateway.ops[1].display_text.startswith("Before.\n\n")
    assert "shell" in gateway.ops[1].display_text


_REPLAY_BASE = after_restart(
    Presentation(
        segments=(
            Segment(
                kind="answer",
                text="🔧 `counter` [1]\n\nHalf of the report",
                tool_trace=(ToolTraceEntry("tool_call_completed", "counter", args_preview="{}", result_preview="1"),),
            ),
        ),
    ),
)
_RESUMED_PREFIX = f"🔧 `counter` [1]\n\nHalf of the report\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n"


async def _run_resumed_stream(
    config: Config,
    response_stream: AsyncIterator[object],
    *,
    hooks: ReplyStreamHooks,
    replaces_text: bool = False,
) -> StreamCompletion:
    return await send_streaming_response(
        provenance=UNRESTRICTED_OUTPUT,
        client=make_matrix_client_mock(user_id="@mindroom_helper:localhost"),
        target=MessageTarget.resolve("!test:localhost", "$thread", "$source"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        response_stream=response_stream,
        replaces_text=replaces_text,
        existing_event_id="$reply",
        adopt_existing_placeholder=True,
        base_presentation=_REPLAY_BASE,
        **hooks,
    )


def _trace_names(content: dict[str, Any]) -> list[str]:
    return [str(event["tool_name"]) for event in content[_TOOL_TRACE_KEY]["events"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_resumed_stream_continues_below_the_stopped_text(config: Config) -> None:
    """The stopped text and its tool calls stay, the restart note follows, and new tools number after the old ones."""
    gateway = _FakeGateway()

    async def continuation() -> AsyncIterator[object]:
        yield TextDelta("The second half.")
        yield ToolStarted(call=ToolExecution(tool_call_id="call-2", tool_name="search_web", tool_args={}).call)
        yield ToolCompleted(
            call=ToolExecution(tool_call_id="call-2", tool_name="search_web", tool_args={}, result="ok").call,
        )

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        await _run_resumed_stream(config, continuation(), hooks=gateway.hooks())

    assert {op.kind for op in gateway.ops} == {"edit"}
    assert all(op.display_text.startswith(_RESUMED_PREFIX) for op in gateway.ops)
    final = gateway.ops[-1]
    assert final.content[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert final.display_text.startswith(f"{_RESUMED_PREFIX}The second half.")
    assert "🔧 `search_web` [2]" in final.display_text
    assert _trace_names(final.content) == ["counter", "search_web"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_resumed_team_stream_numbers_its_tools_after_the_stopped_ones(config: Config) -> None:
    """Team snapshots replace only the continuation, so the stopped text and calls survive every snapshot."""
    gateway = _FakeGateway()
    lookup = ToolTraceEntry(type="tool_call_completed", tool_name="lookup", args_preview="{}", result_preview="x")

    async def team_snapshots() -> AsyncIterator[object]:
        yield StructuredStreamChunk(content="**GeneralAgent**: Checking.")
        yield StructuredStreamChunk(
            content="**GeneralAgent**: Checking.\n\n🔧 `lookup` [1]\n\nDone.",
            tool_trace=[lookup],
        )

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        await _run_resumed_stream(
            config,
            team_snapshots(),
            replaces_text=True,
            hooks=gateway.hooks(),
        )

    final = gateway.ops[-1]
    assert final.display_text == f"{_RESUMED_PREFIX}**GeneralAgent**: Checking.\n\n🔧 `lookup` [2]\n\nDone."
    assert _trace_names(final.content) == ["counter", "lookup"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_stopping_a_resumed_stream_keeps_the_stopped_text(config: Config) -> None:
    """A user stop during the continuation leaves the reply showing the earlier attempt and what followed it."""
    gateway = _FakeGateway()

    async def stopped_continuation() -> AsyncIterator[object]:
        yield TextDelta("The second")
        await gateway.wait_for_ops(1)
        raise asyncio.CancelledError(USER_STOP_CANCEL_MSG)

    with (
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(asyncio.CancelledError),
    ):
        await _run_resumed_stream(config, stopped_continuation(), hooks=gateway.hooks())

    [shown] = gateway.ops
    assert shown.content[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert shown.display_text == f"{_RESUMED_PREFIX}The second"
    assert _trace_names(shown.content) == ["counter"]


@pytest.mark.asyncio
async def test_a_failed_first_resumed_edit_keeps_the_stopped_text(config: Config) -> None:
    """A resumed reply has an acknowledged body even before its first new edit lands."""
    client = make_matrix_client_mock(user_id="@mindroom_helper:localhost")
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", "$thread", "$source"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        event_id="$reply",
        base_presentation=_REPLAY_BASE,
        **reply_hooks(),
    )
    streaming.apply_chunk("The second half")
    streaming._presentation.append_tool_trace(ToolTraceEntry("tool_call_started", "lookup"))
    with patch("mindroom.streaming.edit_message_result", return_value=None):
        assert not await streaming._send_or_edit_message(client)

    streaming.restore_last_delivered_state()
    assert streaming.accumulated_text == ""
    assert streaming.tool_trace == []
    assert streaming.chars_since_last_update == 0
    assert not streaming.has_uncommitted_presentation()
    assert streaming.committed_presentation() == StreamingPresentation("", _RESUMED_PREFIX.rstrip())


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_resumed_team_pause_keeps_its_pending_tool_in_the_reply(config: Config) -> None:
    """The pause snapshot belongs to its span; the acknowledged body and trace markers are rendered for the whole reply."""
    gateway = _FakeGateway()
    suspension = StreamingLifecycleSuspensionError("paused")
    lookup = ToolTraceEntry(type="tool_call_started", tool_name="lookup", args_preview="{}")
    state = {"kind": "team_stream", "members": []}

    async def paused_team() -> AsyncIterator[object]:
        yield StructuredStreamChunk(
            content="**GeneralAgent**: Checking.\n\n🔧 `lookup` [1] ⏳",
            tool_trace=[lookup],
            presentation_state=state,
        )
        await gateway.wait_for_ops(1)
        raise suspension

    with (
        patch("mindroom.streaming.edit_message_result", new=gateway.edit),
        pytest.raises(StreamingLifecycleSuspensionError) as raised,
    ):
        await _run_resumed_stream(
            config,
            paused_team(),
            replaces_text=True,
            hooks=gateway.hooks(),
        )

    presentation = raised.value.presentation
    assert presentation is not None
    assert presentation.response_text == "**GeneralAgent**: Checking.\n\n🔧 `lookup` [1] ⏳"
    assert [entry.tool_name for entry in presentation.tool_trace] == ["lookup"]
    assert presentation.state == state
    assert (
        presentation.acknowledged_body
        == gateway.ops[0].display_text
        == (f"{_RESUMED_PREFIX}**GeneralAgent**: Checking.\n\n🔧 `lookup` [2] ⏳")
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_resumed_stream_that_adds_nothing_shows_the_stopped_text_once(config: Config) -> None:
    """A continuation that ends without any output, such as a declined participation, completes below the restart note."""
    gateway = _FakeGateway()

    async def nothing() -> AsyncIterator[object]:
        if False:
            yield None

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        outcome = await _run_resumed_stream(config, nothing(), hooks=gateway.hooks())

    assert outcome.span.text == ""
    assert outcome.acknowledged_body == _RESUMED_PREFIX.rstrip()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_clock")
async def test_a_resumed_final_event_only_answer_lands_below_the_stopped_text(config: Config) -> None:
    """A continuation that arrives only as its final event still goes below the stopped attempt."""
    gateway = _FakeGateway()

    async def final_only() -> AsyncIterator[object]:
        yield RunFinished(RunRecord(run_id="run-final", content="The second half."))

    with patch("mindroom.streaming.edit_message_result", new=gateway.edit):
        outcome = await _run_resumed_stream(config, final_only(), hooks=gateway.hooks())

    assert outcome.span.text == ""
    assert outcome.answer().text == "The second half."
    assert outcome.acknowledged_body == _RESUMED_PREFIX.rstrip()
    assert outcome.acknowledged_visible_state == "visible_body"
