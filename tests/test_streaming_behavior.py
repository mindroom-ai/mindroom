"""Comprehensive unit tests for streaming behavior with agent edits."""

from __future__ import annotations

import asyncio
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from pydantic import ValidationError

from mindroom import interactive
from mindroom.ai import collect_streamed_response_content
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig, StreamingConfig
from mindroom.constants import (
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_KEY,
    STREAM_STATUS_STREAMING,
    STREAM_VISIBLE_BODY_KEY,
)
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.final_delivery import Completed, FinalDeliveryOutcome, StreamTransportOutcome
from mindroom.history.interrupted_replay import (
    InterruptedReplaySnapshot,
    _render_interrupted_replay_content,
)
from mindroom.hooks import MessageEnvelope
from mindroom.live_frames.frames import LIVE_CHECKPOINT_KEY
from mindroom.live_frames.publisher import LivePublisher
from mindroom.llm.events import TextDelta, ToolCompleted, ToolStarted
from mindroom.llm.runs import RunRequirement, ToolExecution
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, build_edit_event_content, edit_message_result
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.large_messages import calculate_event_size
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.reply_presentation import render_body
from mindroom.reply_turn.inbox import InboxResponses
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import Owned, ResponseSources
from mindroom.response_turn import PausedAttempt, ResponsePausedForApproval
from mindroom.runtime_shutdown import ORDERLY_SHUTDOWN
from mindroom.streaming import (
    _INTERRUPTED_RESPONSE_NOTE,
    _PROGRESS_PLACEHOLDER,
    CANCELLED_RESPONSE_NOTE,
    CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE,
    RESTART_INTERRUPTED_RESPONSE_NOTE,
    PausePresentationError,
    ProgressPermission,
    ReplacementStreamingResponse,
    StreamingDeliveryError,
    StreamingPresentation,
    StreamingResponse,
    _DeliveryRequest,
    _drive_stream_delivery,
    _flush_phase_boundary_if_needed,
    _queue_delivery_request,
    build_restart_interrupted_body,
    clean_partial_reply_text,
    is_interrupted_partial_reply,
    send_streaming_response,
)
from mindroom.streaming import _consume_streaming_chunks as _consume_streaming_chunks_impl
from mindroom.teams.presentation import TeamStreamPresentation
from mindroom.thread_utils import RoomMentionAnalysis
from mindroom.timing import DispatchPipelineTiming
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    StructuredStreamChunk,
    ToolTraceEntry,
    build_tool_trace_content,
    format_tool_started_event,
    tool_markers_in_text,
    tool_markers_out_of_text,
)
from mindroom.tool_system.runtime_context import WorkerProgressEvent, get_worker_progress_pump
from mindroom.workers.models import WorkerReadyProgress
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import _matrix_room, make_test_agent_bot
from tests.conftest import (
    SETTLE_TIMEOUT_SECONDS,
    TEST_PASSWORD,
    bind_runtime_paths,
    drain_coalescing,
    install_runtime_journal_support,
    make_matrix_client_mock,
    message_origin,
    patch_response_runner_module,
    push_stream_chunk,
    request_envelope,
    runtime_paths_for,
    test_runtime_paths,
    unwrap_extracted_collaborator,
)
from tests.identity_helpers import persist_entity_accounts
from tests.response_attempt_helpers import install_direct_response_admission
from tests.streaming_helpers import FakeReplyRecords, reply_hooks

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from mindroom.bot import AgentBot
    from mindroom.response_turn import ResponseTurnContext

IN_PROGRESS_MARKER = " ⋯"
_INTERRUPTION_SUMMARY = "(turn stopped before completion)"


def _shown_body(content: dict[str, Any]) -> str:
    """Return the body MindRoom Chat reads from one sent payload: its replacement's, with its tool markers back."""
    return tool_markers_in_text(content.get("m.new_content", content))["body"]


async def _aiter(*events: object) -> AsyncIterator[object]:
    for event in events:
        yield event


def _answer_stream(text: str) -> Callable[..., AsyncIterator[str]]:
    """Return a turn stream that answers ``text`` each time a turn runs."""

    def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        return _aiter(text)

    return stream


def _render_cleaned_interrupted_replay(body: str) -> str:
    return _render_interrupted_replay_content(
        InterruptedReplaySnapshot(
            user_message="",
            partial_text=clean_partial_reply_text(body),
            completed_tools=(),
            interrupted_tools=(),
            run_metadata={},
        ),
    )


def _make_matrix_client_mock() -> AsyncMock:
    return make_matrix_client_mock(user_id="@mindroom_streaming:localhost")


@asynccontextmanager
async def _noop_typing_indicator(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
    yield


class _ImmediateStreamingResponse(StreamingResponse):
    """A streaming response that sends every update as soon as it arrives."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.update_interval = 0.0
        self.min_update_interval = 0.0
        self.progress_update_interval = 0.0
        self.min_char_update_interval = 0.0
        self.update_char_threshold = 1
        self.min_update_char_threshold = 1


def _make_bot_with_shared_knowledge(
    *,
    tmp_path: Path,
    agent: AgentMatrixUser,
    base_id: str,
) -> AgentBot:
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={
                    "helper": AgentConfig(
                        display_name="HelperAgent",
                        rooms=["!test:localhost"],
                        knowledge_bases=[base_id],
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
                knowledge_bases={base_id: {"path": f"./{base_id}"}},
            ),
        ),
        runtime_paths,
    )
    bot = make_test_agent_bot(
        agent,
        rooms=["!test:localhost"],
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)
    bot.client = _make_matrix_client_mock()
    return bot


async def _finish_delivery(
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
    delivery_task: asyncio.Task[None],
) -> None:
    """Let the delivery owner send what is queued, then end, raising its error."""
    delivery_queue.put_nowait(None)
    await delivery_task


async def _consume_streaming_chunks_for_test(
    client: nio.AsyncClient,
    response_stream: AsyncIterator[object],
    streaming: StreamingResponse,
) -> None:
    delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
    delivery_task = asyncio.create_task(_drive_stream_delivery(client, streaming, delivery_queue))
    try:
        await _consume_streaming_chunks_impl(response_stream, streaming, delivery_queue)
    finally:
        await _finish_delivery(delivery_queue, delivery_task)


@pytest.mark.asyncio
async def test_delivery_queue_bounds_optional_updates() -> None:
    """A stalled delivery owner should retain bounded optional updates while preserving barriers."""
    delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()

    for _ in range(100):
        _queue_delivery_request(delivery_queue, progress_hint=True)

    assert delivery_queue.qsize() == 32
    capture = _queue_delivery_request(delivery_queue, phase_boundary_flush=True, wait_for_capture=True)
    assert capture is not None
    assert delivery_queue.qsize() == 33
    _queue_delivery_request(delivery_queue, force_refresh=True)
    assert delivery_queue.qsize() == 34


def _call(name: str) -> ToolTraceEntry:
    return ToolTraceEntry(type="tool_call_started", tool_name=name)


@pytest.mark.parametrize(
    ("existing", "incoming", "expected"),
    [
        pytest.param(["a"], ["a", "b"], ["a", "b"], id="incoming-extends"),
        pytest.param(["a", "b"], ["a"], ["a", "b"], id="incoming-is-a-shorter-prefix"),
        pytest.param(["a"], ["b"], ["b"], id="same-length-takes-incoming"),
        pytest.param(["a", "b", "c"], ["x", "y"], ["a", "b", "c"], id="longer-existing-wins"),
    ],
)
def test_a_tool_trace_snapshot_never_drops_the_longer_trace(
    tmp_path: Path,
    existing: list[str],
    incoming: list[str],
    expected: list[str],
) -> None:
    """A snapshot from another stream style keeps the longer trace, and a same-length one replaces it."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    streaming.tool_trace = [_call(name) for name in existing]

    streaming.apply_tool_trace_snapshot([_call(name) for name in incoming])

    assert [entry.tool_name for entry in streaming.tool_trace] == expected


@pytest.mark.asyncio
async def test_dropped_optional_delivery_still_sends_latest_visible_text(tmp_path: Path) -> None:
    """Queued optional work reads live state, so dropped superseded requests cannot strand text."""
    mock_client = _make_matrix_client_mock()
    mock_response = MagicMock()
    mock_response.__class__ = nio.RoomSendResponse
    mock_response.event_id = "$latest_visible_text"
    mock_client.room_send.return_value = mock_response
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        update_interval=10.0,
        min_update_interval=10.0,
        interval_ramp_seconds=0.0,
        update_char_threshold=1,
        min_update_char_threshold=1,
        min_char_update_interval=0.0,
        **reply_hooks(),
    )
    streaming.last_update = float("-inf")
    streaming.accumulated_text = "stale body"
    streaming.chars_since_last_update = len(streaming.accumulated_text)
    delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()

    for _ in range(32):
        _queue_delivery_request(delivery_queue)

    streaming.accumulated_text = "latest body"
    streaming.chars_since_last_update = len(streaming.accumulated_text)
    assert _queue_delivery_request(delivery_queue) is None
    assert delivery_queue.qsize() == 32

    delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
    await _finish_delivery(delivery_queue, delivery_task)

    mock_client.room_send.assert_awaited_once()
    assert mock_client.room_send.await_args.kwargs["content"]["body"] == "latest body"


@pytest.mark.asyncio
async def test_a_progress_edit_its_records_defer_is_skipped_not_failed(tmp_path: Path) -> None:
    """While an earlier durable write of the reply is unresolved, progress waits; a later edit shows it."""
    mock_client = _make_matrix_client_mock()
    mock_response = MagicMock()
    mock_response.__class__ = nio.RoomSendResponse
    mock_response.event_id = "$edit"
    mock_client.room_send.return_value = mock_response
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    records = FakeReplyRecords(progress_permissions=[ProgressPermission.DEFER, ProgressPermission.SEND])
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        update_interval=10.0,
        min_update_interval=10.0,
        interval_ramp_seconds=0.0,
        update_char_threshold=1,
        min_update_char_threshold=1,
        min_char_update_interval=0.0,
        **records.hooks(),
    )
    streaming.event_id = "$reply"
    streaming.accumulated_text = "progress"
    streaming.chars_since_last_update = len(streaming.accumulated_text)

    assert await streaming._send_or_edit_message(mock_client)
    mock_client.room_send.assert_not_awaited()
    streaming.accumulated_text = "more progress"
    assert await streaming._send_or_edit_message(mock_client)
    mock_client.room_send.assert_awaited_once()
    assert mock_client.room_send.await_args.kwargs["content"]["m.new_content"]["body"] == "more progress"


@pytest.fixture
def mock_helper_agent() -> AgentMatrixUser:
    """Create a mock helper agent user."""
    return AgentMatrixUser(
        agent_name="helper",
        password=TEST_PASSWORD,
        display_name="HelperAgent",
        user_id="@mindroom_helper:localhost",
    )


@pytest.fixture
def mock_calculator_agent() -> AgentMatrixUser:
    """Create a mock calculator agent user."""
    return AgentMatrixUser(
        agent_name="calculator",
        password=TEST_PASSWORD,
        display_name="CalculatorAgent",
        user_id="@mindroom_calculator:localhost",
    )


class TestStreamingBehavior:
    """Test the complete streaming behavior including agent interactions."""

    def setup_method(self) -> None:
        """Set up test config."""
        runtime_paths = test_runtime_paths(Path(tempfile.mkdtemp()))
        self.config = bind_runtime_paths(
            with_current_room_member_access(
                Config(
                    agents={
                        "helper": AgentConfig(display_name="HelperAgent", rooms=["!test:localhost"]),
                        "calculator": AgentConfig(display_name="CalculatorAgent", rooms=["!test:localhost"]),
                    },
                    teams={},
                    room_models={},
                    models={"default": ModelConfig(provider="ollama", id="test-model")},
                    router=RouterConfig(model="default"),
                ),
            ),
            runtime_paths,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "not_streamed"])
    @patch("mindroom.response_runner.stream_agent_response")
    @patch("mindroom.response_runner.should_use_streaming")
    async def test_streaming_agent_mentions_another_agent(  # noqa: PLR0915
        self,
        mock_should_use_streaming: AsyncMock,
        mock_stream_agent_response: MagicMock,
        mock_helper_agent: AgentMatrixUser,
        mock_calculator_agent: AgentMatrixUser,
        streaming: bool,
    ) -> None:
        """Test complete flow of one agent replying, streamed or not, and mentioning another."""

        # Configure streaming - the helper streams when enabled, the calculator never does
        def side_effect(
            client: object,
            room_id: str,
            requester_user_id: str | None = None,
            enable_streaming: bool = True,
        ) -> bool:
            _ = (client, room_id, requester_user_id)
            return enable_streaming

        mock_should_use_streaming.side_effect = side_effect

        # Set up helper bot (the one that will stream)
        config = self.config
        config.defaults.enable_streaming = streaming
        config.agents["hidden"] = AgentConfig(display_name="Hidden Personal Agent")
        persist_entity_accounts(config, runtime_paths_for(config))

        helper_bot = make_test_agent_bot(
            mock_helper_agent,
            rooms=["!test:localhost"],
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
        install_direct_response_admission(helper_bot)
        install_runtime_journal_support(helper_bot)
        helper_bot.client = _make_matrix_client_mock()

        # Set up calculator bot (the one that will be mentioned) with its own non-streaming config
        config = bind_runtime_paths(self.config, runtime_paths_for(self.config))
        config.defaults.enable_streaming = False

        calc_bot = make_test_agent_bot(
            mock_calculator_agent,
            rooms=["!test:localhost"],
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
        install_direct_response_admission(calc_bot)
        install_runtime_journal_support(calc_bot)
        calc_bot.client = _make_matrix_client_mock()

        # Mock successful room_send responses
        mock_send_response = MagicMock()
        mock_send_response.__class__ = nio.RoomSendResponse
        mock_send_response.event_id = "$helper_response_123"
        helper_bot.client.room_send.return_value = mock_send_response
        calc_bot.client.room_send.return_value = mock_send_response

        # Each bot's turn answers through its stream: the helper mentions the calculator, which answers "4".
        answered: list[str] = []

        def answer(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[object]:
            answered.append(ctx.entity_label)
            if ctx.entity_label == "helper":
                return _aiter("I don't know @hidden. ", "@calculator what's 2+2?")
            return _aiter("4")

        mock_stream_agent_response.side_effect = answer

        # Set up room
        mock_room = _matrix_room(
            "!test:localhost",
            helper_bot.matrix_id.full_id,
            user_ids=("@user:localhost", helper_bot.matrix_id.full_id, calc_bot.matrix_id.full_id),
        )
        helper_bot.client.rooms[mock_room.room_id] = mock_room
        calc_bot.client.rooms[mock_room.room_id] = mock_room

        # User asks helper for help
        user_event = MagicMock()
        user_event.sender = "@user:localhost"
        user_event.body = "@mindroom_helper:localhost can you help me with math?"
        user_event.event_id = "$user_msg_123"
        user_event.source = {
            "content": {
                "body": "@mindroom_helper:localhost can you help me with math?",
                "m.mentions": {"user_ids": ["@mindroom_helper:localhost"]},
            },
        }

        # Mock that we're mentioned
        with patch("mindroom.conversation_resolver.analyze_message_mentions") as mock_check:
            mentioned = [MatrixID.parse("@mindroom_helper:localhost")]
            mock_check.return_value = RoomMentionAnalysis(mentioned, [], mentioned, True, False)

            # Process message with helper bot - it should stream a response
            await helper_bot._on_message(mock_room, user_event)
            await drain_coalescing(helper_bot)

        # The helper posted a placeholder, streamed into it if streaming, and delivered its final text as an edit.
        placeholder_content, *streaming_edit_contents, final_edit_content = (
            call.kwargs["content"] for call in helper_bot.client.room_send.call_args_list
        )
        assert len(streaming_edit_contents) == int(streaming)
        assert final_edit_content[STREAM_STATUS_KEY] == STREAM_STATUS_COMPLETED
        assert answered == ["helper"]
        for content in (*streaming_edit_contents, final_edit_content):
            visible = content["m.new_content"]
            assert "@hidden" in visible["body"]
            assert "Hidden Personal Agent" not in visible["formatted_body"]
            assert "@mindroom_hidden:localhost" not in visible["formatted_body"]
            assert "@mindroom_hidden:localhost" not in visible.get("m.mentions", {}).get("user_ids", [])
        assert final_edit_content["m.new_content"]["m.mentions"]["user_ids"] == [calc_bot.matrix_id.full_id]
        assert (
            f"https://matrix.to/#/{calc_bot.matrix_id.full_id}" in final_edit_content["m.new_content"]["formatted_body"]
        )

        def helper_event(event_id: str, content: dict[str, object]) -> nio.RoomMessageText:
            return nio.RoomMessageText.from_dict(
                {
                    "content": content,
                    "event_id": event_id,
                    "sender": "@mindroom_helper:localhost",
                    "origin_server_ts": 1234567890,
                    "room_id": "!test:localhost",
                    "type": "m.room.message",
                },
            )

        for event in (
            helper_event("$helper_response_123", placeholder_content),
            *(helper_event("$helper_streaming_edit", content) for content in streaming_edit_contents),
        ):
            await calc_bot._on_message(mock_room, event)
            await drain_coalescing(calc_bot)

        assert calc_bot.client.room_send.call_count == 0
        assert answered == ["helper"]

        # The final edit wakes the calculator once, however often it is delivered.
        final_edit = helper_event("$helper_final_edit", final_edit_content)
        for _ in range(2):
            await calc_bot._on_message(mock_room, final_edit)
            await drain_coalescing(calc_bot)

        assert calc_bot.client.room_send.call_count == 2  # thinking + final
        assert answered == ["helper", "calculator"]

    @pytest.mark.asyncio
    @patch("mindroom.response_runner.stream_agent_response")
    async def test_agent_responds_only_to_final_message(
        self,
        mock_stream_agent_response: MagicMock,
        mock_calculator_agent: AgentMatrixUser,
    ) -> None:
        """Test that agents respond to the final complete message, not edits."""
        # Set up calculator bot
        config = self.config
        config.defaults.enable_streaming = False

        calc_bot = make_test_agent_bot(
            mock_calculator_agent,
            rooms=["!test:localhost"],
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
        install_direct_response_admission(calc_bot)
        install_runtime_journal_support(calc_bot)
        calc_bot.client = _make_matrix_client_mock()

        # Mock successful room_send response
        mock_send_response = MagicMock()
        mock_send_response.__class__ = nio.RoomSendResponse
        calc_bot.client.room_send.return_value = mock_send_response

        # Mock the turn's answer
        mock_stream_agent_response.side_effect = _answer_stream("4")

        # Set up room
        mock_room = _matrix_room(
            "!test:localhost",
            calc_bot.matrix_id.full_id,
            user_ids=(calc_bot.matrix_id.full_id, "@mindroom_helper:localhost"),
        )

        # Helper sends initial complete message mentioning calculator
        initial_event = MagicMock()
        initial_event.sender = "@mindroom_helper:localhost"
        initial_event.body = "Hey @mindroom_calculator:localhost, what's 2+2?"
        initial_event.event_id = "$helper_msg_123"
        initial_event.source = {
            "content": {
                "body": "Hey @mindroom_calculator:localhost, what's 2+2?",
                "m.mentions": {"user_ids": ["@mindroom_calculator:localhost"]},
            },
        }

        # Process initial message - calculator SHOULD respond
        await calc_bot._on_message(mock_room, initial_event)
        await drain_coalescing(calc_bot)
        assert calc_bot.client.room_send.call_count == 2  # thinking + final
        assert mock_stream_agent_response.call_count == 1

        # Reset mocks
        calc_bot.client.room_send.reset_mock()
        mock_stream_agent_response.reset_mock()

        # Helper edits to add more context (simulating streaming)
        edit_event = MagicMock()
        edit_event.sender = "@mindroom_helper:localhost"
        edit_event.body = "* Hey @mindroom_calculator:localhost, what's 2+2? I need this for a calculation."
        edit_event.event_id = "$helper_edit_456"
        edit_event.source = {
            "content": {
                "body": "* Hey @mindroom_calculator:localhost, what's 2+2? I need this for a calculation.",
                "m.mentions": {"user_ids": ["@mindroom_calculator:localhost"]},
                "m.relates_to": {
                    "rel_type": "m.replace",
                    "event_id": "$helper_msg_123",
                },
            },
        }

        # Process edit - calculator should NOT respond again
        await calc_bot._on_message(mock_room, edit_event)
        await drain_coalescing(calc_bot)
        assert calc_bot.client.room_send.call_count == 0
        assert mock_stream_agent_response.call_count == 0

    @pytest.mark.asyncio
    async def test_streaming_response_flow(self) -> None:
        """Test the StreamingResponse class behavior."""
        # Create a mock client
        mock_client = _make_matrix_client_mock()
        mock_send_response = MagicMock()
        mock_send_response.__class__ = nio.RoomSendResponse
        mock_send_response.event_id = "$stream_123"
        mock_client.room_send.return_value = mock_send_response

        # Create streaming response
        config = self.config
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=config,
            runtime_paths=runtime_paths_for(config),
            **reply_hooks(),
        )

        # Simulate streaming chunks
        await push_stream_chunk(streaming, "Hello ", mock_client)
        assert streaming.accumulated_text == "Hello "

        # Should send initial message
        assert mock_client.room_send.call_count == 1
        assert streaming.event_id == "$stream_123"

        # Add more content immediately (should not trigger update yet)
        await push_stream_chunk(streaming, "world", mock_client)
        assert streaming.accumulated_text == "Hello world"
        # Should NOT send edit because not enough time has passed
        assert mock_client.room_send.call_count == 1

        # Simulate time passing (lower interval to speed up test)
        streaming.update_interval = 0.05
        await asyncio.sleep(0.06)

        # Add more content after delay
        await push_stream_chunk(streaming, "!", mock_client)
        assert streaming.accumulated_text == "Hello world!"
        # NOW it should send an edit
        assert mock_client.room_send.call_count == 2

        # Force finalize
        await streaming.finalize(mock_client)
        # Should send final edit
        assert mock_client.room_send.call_count >= 2

        # Check the final content
        assert streaming.accumulated_text == "Hello world!"

        # Check the edit content
        last_call = mock_client.room_send.call_args_list[-1]
        content = last_call[1]["content"]
        assert content["m.relates_to"]["rel_type"] == "m.replace"
        assert content["m.relates_to"]["event_id"] == "$stream_123"

    @pytest.mark.asyncio
    async def test_oversized_nonterminal_sidecar_edits_are_rate_limited(self) -> None:
        """Oversized in-progress edits should not burst sidecar uploads while final still sends."""
        mock_client = _make_matrix_client_mock()
        now = {"value": 100.0}
        delivered_edits: list[dict[str, object]] = []

        async def delivered_edit(
            _client: nio.AsyncClient,
            _room_id: str,
            event_id: str,
            new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            delivered_edits.append(
                build_edit_event_content(event_id=event_id, new_content=new_content, new_text=new_text),
            )
            return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(new_content))

        mock_edit = AsyncMock(side_effect=delivered_edit)
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", "$thread_123", "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **FakeReplyRecords(edit=mock_edit).hooks(),
        )
        streaming.event_id = "$stream_123"
        streaming.accumulated_text = "x" * 40000

        with (
            patch("mindroom.matrix.large_messages.monotonic", side_effect=lambda: now["value"]),
            patch("mindroom.streaming.edit_message_result", new=mock_edit),
        ):
            assert await streaming._send_or_edit_message(mock_client)
            assert mock_edit.await_count == 1
            # Every oversized edit exceeds 27 KB, so its size-proportional
            # interval always outlasts the 5 s floor.
            interval = calculate_event_size(delivered_edits[0]) / 4096
            assert interval > 5.0

            now["value"] = 100.0 + interval - 1.0
            streaming.accumulated_text += "y"
            streaming._mark_nonadditive_text_mutation()
            assert await streaming._send_or_edit_message(mock_client)
            assert mock_edit.await_count == 1

            now["value"] = 100.0 + interval
            streaming.accumulated_text += "z"
            streaming._mark_nonadditive_text_mutation()
            assert await streaming._send_or_edit_message(mock_client)
            assert mock_edit.await_count == 2

            streaming.accumulated_text += " final"
            await streaming.finalize(mock_client)
            assert mock_edit.await_count == 3

    @pytest.mark.asyncio
    async def test_rate_limited_oversized_nonterminal_edit_resolves_capture_completion(self) -> None:
        """Skipping an oversized in-progress edit should still unblock capture waiters."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", "$thread_123", "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming.event_id = "$stream_123"
        streaming.accumulated_text = "x" * 40000
        streaming._send_content = AsyncMock(return_value=True)
        capture_completion = asyncio.get_running_loop().create_future()

        with patch("mindroom.matrix.large_messages.monotonic", side_effect=[100.0, 101.0]):
            assert await streaming._send_or_edit_message(mock_client)
            streaming.accumulated_text += "y"
            streaming._mark_nonadditive_text_mutation()
            assert await streaming._send_or_edit_message(
                mock_client,
                capture_completions=(capture_completion,),
            )

        assert streaming._send_content.await_count == 1
        assert capture_completion.done()
        assert capture_completion.result() is None

    def test_streaming_update_interval_starts_fast_then_slows(self) -> None:
        """Test progressive throttling: frequent edits first, slower later."""
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            min_update_interval=0.5,
            interval_ramp_seconds=15.0,
            **reply_hooks(),
        )
        streaming.stream_started_at = 100.0

        start = streaming._current_update_interval(100.0)
        mid = streaming._current_update_interval(107.5)
        end = streaming._current_update_interval(115.0)
        after = streaming._current_update_interval(130.0)

        assert start == pytest.approx(0.5)
        assert mid == pytest.approx(2.75)
        assert end == pytest.approx(5.0)
        assert after == pytest.approx(5.0)

    def test_streaming_char_threshold_starts_small_then_grows(self) -> None:
        """Character trigger should ramp from a low threshold to steady-state."""
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_char_threshold=180,
            min_update_char_threshold=30,
            interval_ramp_seconds=15.0,
            **reply_hooks(),
        )
        streaming.stream_started_at = 100.0

        start = streaming._current_char_threshold(100.0)
        mid = streaming._current_char_threshold(107.5)
        end = streaming._current_char_threshold(115.0)
        after = streaming._current_char_threshold(130.0)

        assert start == 30
        assert mid == 105
        assert end == 180
        assert after == 180

    def test_replacement_streaming_tracks_chars_since_last_update(self) -> None:
        """Replacement streams should still advance char-trigger counters."""
        streaming = ReplacementStreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )

        streaming._update("abc")
        streaming._update("abcdef")

        assert streaming.accumulated_text == "abcdef"
        assert streaming.chars_since_last_update == 9

    def test_stream_started_at_not_set_before_first_send(self) -> None:
        """Test that stream_started_at is None until first _throttled_send."""
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        assert streaming.stream_started_at is None
        # Before stream starts, ramp is inactive so steady-state interval is returned
        assert streaming._current_update_interval(999.0) == streaming.update_interval

    def test_is_interrupted_partial_reply_detects_terminal_markers(self) -> None:
        """Interrupted partial-reply detection should recognize shared cancelled/error notes."""
        assert is_interrupted_partial_reply(f"Draft answer\n\n{CANCELLED_RESPONSE_NOTE}")
        assert is_interrupted_partial_reply("Draft answer\n\n**[Response interrupted by an error: boom]**")
        assert is_interrupted_partial_reply("Draft [cancelled]   ")
        assert not is_interrupted_partial_reply("Discuss [error] in this sentence")
        assert not is_interrupted_partial_reply("Finished answer")
        assert not is_interrupted_partial_reply(None)

    def test_is_interrupted_partial_reply_recognises_all_three_variants(self) -> None:
        """Interrupted partial-reply detection should recognize every live cancel note."""
        assert is_interrupted_partial_reply(f"Draft answer\n\n{CANCELLED_RESPONSE_NOTE}")
        assert is_interrupted_partial_reply(f"Draft answer\n\n{_INTERRUPTED_RESPONSE_NOTE}")
        assert is_interrupted_partial_reply(build_restart_interrupted_body("Draft answer"))

    def test_clean_partial_reply_text_strips_shared_markers(self) -> None:
        """Shared partial-reply cleanup should normalize cancelled/error/placeholder bodies."""
        assert clean_partial_reply_text(f"Draft answer\n\n{CANCELLED_RESPONSE_NOTE}") == "Draft answer"
        assert (
            clean_partial_reply_text("Draft answer\n\n**[Response interrupted by an error: boom]**") == "Draft answer"
        )
        assert clean_partial_reply_text("Draft [error]") == "Draft"
        assert clean_partial_reply_text(_PROGRESS_PLACEHOLDER) == ""
        assert clean_partial_reply_text("🤝 Team Response: Thinking...") == ""
        assert clean_partial_reply_text("...") == ""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("Draft [cancelled] [error]", "Draft [cancelled]"),
            ("Draft [error] [cancelled]", "Draft"),
            ("Draft **[Response cancelled by user]** [error]", "Draft"),
            ("Draft [error] **[Response cancelled by user]**", "Draft [error]"),
        ],
    )
    def test_clean_partial_reply_text_preserves_marker_stripping_order(self, body: str, expected: str) -> None:
        """Strip historical suffixes once in order before removing current notes."""
        assert clean_partial_reply_text(body) == expected

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(f"Draft answer\n\n{CANCELLED_RESPONSE_NOTE}", id="user-stop"),
            pytest.param(build_restart_interrupted_body("Draft answer"), id="restart"),
            pytest.param(f"Draft answer\n\n{_INTERRUPTED_RESPONSE_NOTE}", id="interrupted"),
        ],
    )
    def test_clean_partial_reply_text_normalises_each_stop_label_to_interrupted_marker(self, body: str) -> None:
        """User-stop, restart, and generic interruption labels collapse to the canonical interrupted replay marker."""
        assert _render_cleaned_interrupted_replay(body) == f"Draft answer\n\n{_INTERRUPTION_SUMMARY}"

    def test_build_restart_interrupted_body_does_not_stack_duplicate_notes(self) -> None:
        """Repeated restart interruptions must not stack duplicate consecutive restart notes."""
        once = build_restart_interrupted_body("Draft answer")
        assert once == f"Draft answer\n\n{RESTART_INTERRUPTED_RESPONSE_NOTE}"
        assert build_restart_interrupted_body(once) == once
        assert build_restart_interrupted_body(f"{once}\n\n") == once
        assert build_restart_interrupted_body(RESTART_INTERRUPTED_RESPONSE_NOTE) == RESTART_INTERRUPTED_RESPONSE_NOTE

        custom_once = build_restart_interrupted_body("Draft answer", note=CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE)
        assert build_restart_interrupted_body(custom_once, note=CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE) == custom_once

    def test_clean_partial_reply_text_strips_repeated_trailing_notes(self) -> None:
        """Historical messages with stacked restart notes are cleaned back to the underlying partial text."""
        stacked = (
            f"Draft answer\n\n{RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n"
            f"{RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n{CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE}"
        )
        assert clean_partial_reply_text(stacked) == "Draft answer"
        assert (
            clean_partial_reply_text(f"{RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n{RESTART_INTERRUPTED_RESPONSE_NOTE}")
            == ""
        )

    @pytest.mark.asyncio
    async def test_throttled_send_uses_ramp_interval(self) -> None:
        """Integration test: _throttled_send respects the ramped interval."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_456"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            min_update_interval=0.5,
            interval_ramp_seconds=15.0,
            **reply_hooks(),
        )
        streaming.accumulated_text = "hello"

        # First call sets stream_started_at and sends immediately (last_update=0)
        await streaming._throttled_send(mock_client)
        assert streaming.stream_started_at is not None
        assert mock_client.room_send.call_count == 1

    @pytest.mark.asyncio
    async def test_char_threshold_can_trigger_before_time_interval(self) -> None:
        """Large enough text chunks should trigger an update even before time interval elapses."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_char_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            update_char_threshold=5,
            min_update_char_threshold=5,
            min_char_update_interval=0.0,
            **reply_hooks(),
        )
        streaming.last_update = time.time()

        await push_stream_chunk(streaming, "hello", mock_client)

        assert mock_client.room_send.call_count == 1
        assert streaming.event_id == "$stream_char_1"

    @pytest.mark.asyncio
    async def test_pre_tool_flush_fires_on_immediate_tool_start(self) -> None:
        """Tool-start phase boundaries should flush buffered text immediately in both visible and hidden modes."""

        async def run_case(*, show_tool_calls: bool) -> list[str]:
            mock_client = _make_matrix_client_mock()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = "$stream_tool_1"
            mock_client.room_send.return_value = mock_response

            streaming = StreamingResponse(
                provenance=UNRESTRICTED_OUTPUT,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                update_interval=10.0,
                min_update_interval=10.0,
                interval_ramp_seconds=0.0,
                max_idle=0.25,
                show_tool_calls=show_tool_calls,
                **reply_hooks(),
            )
            streaming.last_update = 100.0
            streaming.stream_started_at = 100.0

            async def response_stream() -> AsyncIterator[object]:
                yield "Hello, this is a partial wo"
                yield ToolStarted(
                    call=ToolExecution(
                        tool_call_id="call-search_web",
                        tool_name="search_web",
                        tool_args={"q": "mindroom"},
                    ).call,
                )

            with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0, 100.0, 100.0, 100.0]):
                await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)
            await streaming.finalize(mock_client)

            assert mock_client.room_send.call_count == 2
            return [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]

        visible_bodies = await run_case(show_tool_calls=True)
        assert visible_bodies[0].startswith("Hello, this is a partial wo")
        assert "search_web" in visible_bodies[0]
        assert visible_bodies[1].startswith("Hello, this is a partial wo")
        assert "search_web" in visible_bodies[1]

        hidden_bodies = await run_case(show_tool_calls=False)
        assert hidden_bodies[0] == "Hello, this is a partial wo"
        assert hidden_bodies[1] == "Hello, this is a partial wo"

    @pytest.mark.asyncio
    async def test_pre_tool_flush_does_not_double_emit_after_idle_gap(self) -> None:
        """Tool-start after an idle gap should not emit an extra edit before finalization."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_tool_gap_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=48,
            min_update_char_threshold=48,
            min_char_update_interval=0.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def response_stream() -> AsyncIterator[object]:
            yield "x" * 40
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0, 105.0, 105.0, 105.0]):
            await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)
        await streaming.finalize(mock_client)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert bodies[0].startswith("x" * 40)
        assert "search_web" in bodies[0]
        assert "search_web" in bodies[1]

    @pytest.mark.asyncio
    async def test_visible_tool_start_does_not_block_subsequent_stream_events_on_matrix_send(self) -> None:
        """Visible tool-start refreshes must not backpressure later stream events on Matrix I/O."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_send_to_finish = asyncio.Event()
        second_yield_started = asyncio.Event()

        async def slow_room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            first_send_started.set()
            await allow_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = "$tool_start_backpressure"
            return mock_response

        mock_client.room_send.side_effect = slow_room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )
            second_yield_started.set()
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        consume_task = asyncio.create_task(_consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue))

        await first_send_started.wait()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert second_yield_started.is_set()

        allow_send_to_finish.set()
        await consume_task
        await _finish_delivery(delivery_queue, delivery_task)

    @pytest.mark.asyncio
    async def test_visible_tool_start_burst_coalesces_to_one_nonterminal_send(self) -> None:
        """Rapid visible tool-start bursts should not emit one Matrix edit per tool."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_send_to_finish = asyncio.Event()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$tool_start_burst"

        async def slow_room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            first_send_started.set()
            await allow_send_to_finish.wait()
            return mock_response

        mock_client.room_send.side_effect = slow_room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            min_char_update_interval=10.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        consume_task = asyncio.create_task(_consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue))

        await first_send_started.wait()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        allow_send_to_finish.set()
        await consume_task
        await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 1
        assert "search_web" in streaming.accumulated_text
        assert "save_file" in streaming.accumulated_text

    @pytest.mark.asyncio
    async def test_visible_tool_start_arriving_during_inflight_refresh_gets_sent_before_finalize(self) -> None:
        """A later visible tool start must not wait for finalization when the earlier refresh is still in flight."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_first_send_to_finish = asyncio.Event()
        send_count = 0

        async def slow_room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            nonlocal send_count
            _ = (args, kwargs)
            send_count += 1
            if send_count == 1:
                first_send_started.set()
                await allow_first_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = f"$tool_start_inflight_{send_count}"
            return mock_response

        mock_client.room_send.side_effect = slow_room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=10.0,
            progress_update_interval=10.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )
            await first_send_started.wait()
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        consume_task = asyncio.create_task(_consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue))

        await first_send_started.wait()
        await asyncio.sleep(0)
        allow_first_send_to_finish.set()
        await consume_task
        await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "search_web" in bodies[0]
        assert "save_file" in bodies[1]

    @pytest.mark.asyncio
    async def test_back_to_back_visible_tool_starts_refresh_immediately_without_intervening_text(self) -> None:
        """Back-to-back visible tool starts should both surface before finalization."""
        mock_client = _make_matrix_client_mock()
        send_count = 0

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            nonlocal send_count
            _ = (args, kwargs)
            send_count += 1
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = f"$tool_start_post_delta_{send_count}"
            return mock_response

        mock_client.room_send.side_effect = room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=10.0,
            progress_update_interval=10.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def first_response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )

        with patch("mindroom.streaming.time.time", return_value=100.0):
            await _consume_streaming_chunks_for_test(mock_client, first_response_stream(), streaming)

        async def second_response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        with patch("mindroom.streaming.time.time", return_value=100.1):
            await _consume_streaming_chunks_for_test(mock_client, second_response_stream(), streaming)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "search_web" in bodies[0]
        assert "save_file" in bodies[1]

    @pytest.mark.asyncio
    async def test_visible_tool_start_after_intervening_edit_refreshes_immediately(self) -> None:
        """A later visible tool start should refresh immediately once another edit has already landed."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$tool_start_after_text"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=1,
            min_update_char_threshold=1,
            min_char_update_interval=0.0,
            progress_update_interval=10.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            yield "x"
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)

        assert mock_client.room_send.call_count == 3
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "search_web" in bodies[0]
        assert "save_file" not in bodies[1]
        assert "save_file" in bodies[2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("show_tool_calls", "streaming_cls", "event_id"),
        [
            pytest.param(False, StreamingResponse, "$hidden_tool_start_backpressure", id="hidden"),
            pytest.param(True, ReplacementStreamingResponse, "$visible_tool_start_backpressure", id="visible"),
        ],
    )
    async def test_tool_start_does_not_block_subsequent_stream_events_on_matrix_send(
        self,
        show_tool_calls: bool,
        streaming_cls: type[StreamingResponse],
        event_id: str,
    ) -> None:
        """Tool-start capture waits should not block later stream events while Matrix I/O is in flight."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_send_to_finish = asyncio.Event()
        second_yield_started = asyncio.Event()

        async def slow_room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            first_send_started.set()
            await allow_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = event_id
            return mock_response

        mock_client.room_send.side_effect = slow_room_send

        streaming = streaming_cls(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=1,
            min_update_char_threshold=1,
            min_char_update_interval=0.0,
            max_idle=10.0,
            show_tool_calls=show_tool_calls,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def response_stream() -> AsyncIterator[object]:
            yield "x"
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )
            second_yield_started.set()
            yield "after"

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        consume_task = asyncio.create_task(_consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue))

        await first_send_started.wait()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert second_yield_started.is_set()

        allow_send_to_finish.set()
        await consume_task
        await _finish_delivery(delivery_queue, delivery_task)

    @pytest.mark.asyncio
    async def test_visible_tool_start_after_unsent_text_refreshes_immediately(self) -> None:
        """A same-tick visible tool start should still bypass the boundary refresh gate."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$tool_start_after_unsent_text"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=10.0,
            progress_update_interval=10.0,
            max_idle=10.0,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0
        streaming.last_boundary_refresh_at = 100.0
        streaming.accumulated_text = "\n\n🔧 `search_web` [1] ⏳\nx\n\n🔧 `save_file` [2] ⏳\n"
        streaming.chars_since_last_update = len(streaming.accumulated_text)

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        delivery_queue.put_nowait(
            _DeliveryRequest(
                boundary_refresh=True,
                prior_delta_at=100.0,
                boundary_refresh_prior_delta_at=100.0,
            ),
        )

        with patch("mindroom.streaming.time.time", return_value=100.0):
            await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 1
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "search_web" in bodies[-1]
        assert "save_file" in bodies[-1]

    @pytest.mark.asyncio
    async def test_idle_flush_fires_on_tool_completion_after_pause(self) -> None:
        """A paused tool completion should emit before finalization via the idle trigger."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_tool_complete_1"
        first_send_seen = asyncio.Event()

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            first_send_seen.set()
            return mock_response

        mock_client.room_send.side_effect = room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        tool = ToolExecution(
            tool_call_id="call-search_web",
            tool_name="search_web",
            tool_args={"q": "mindroom"},
            result="ok",
        )

        now = 100.0

        async def response_stream() -> AsyncIterator[object]:
            nonlocal now
            yield ToolStarted(call=tool.call)
            await first_send_seen.wait()
            now = 100.5
            yield ToolCompleted(call=tool.call)

        with patch("mindroom.streaming.time.time", side_effect=lambda: now):
            await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "⏳" in bodies[0]
        assert "⏳" not in bodies[1]

    @pytest.mark.asyncio
    async def test_idle_flush_fires_on_text_after_pause(self) -> None:
        """A long gap before the next text chunk should trigger an idle flush on that text event."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming._send_content = AsyncMock(return_value=True)

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0]):
            await push_stream_chunk(streaming, "first", mock_client)

        assert streaming._send_content.await_count == 0

        with patch("mindroom.streaming.time.time", side_effect=[105.0, 105.0, 105.0]):
            await push_stream_chunk(streaming, " second", mock_client)

        assert streaming._send_content.await_count == 1
        assert streaming.last_delta_at == 105.0
        assert streaming.chars_since_last_update == 0

    @pytest.mark.asyncio
    async def test_phase_boundary_flush_ignores_whitespace_only_buffer(self) -> None:
        """Whitespace-only pre-tool flushes should not consume the first visible send window."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_whitespace_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=10.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")

        with patch("mindroom.streaming.time.time", return_value=100.0):
            streaming._update("\n")

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        await _flush_phase_boundary_if_needed(streaming, delivery_queue)

        with patch("mindroom.streaming.time.time", return_value=101.0):
            await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 0
        assert streaming.last_update == float("-inf")
        assert streaming.chars_since_last_update == 1

        with patch("mindroom.streaming.time.time", side_effect=[102.0, 102.0, 102.0]):
            await push_stream_chunk(streaming, "Hi", mock_client)

        assert mock_client.room_send.call_count == 1

    @pytest.mark.asyncio
    async def test_edits_that_land_behind_live_text_keep_the_throttle(self) -> None:
        """A stream that outruns every edit's round trip still gets throttled edits, not one per delta."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=1.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=100,
            min_char_update_interval=0.35,
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")
        delta_seconds = 0.025
        clock = 100.0
        send_times: list[float] = []

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            send_times.append(clock)
            # The model streams on while the edit is in flight, so every edit lands behind the live text.
            streaming._update("x" * 41)
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = "$fast_stream"
            return mock_response

        mock_client.room_send.side_effect = room_send

        with patch("mindroom.streaming.time.time", side_effect=lambda: clock):
            for _ in range(120):
                clock += delta_seconds
                await push_stream_chunk(streaming, "tok ", mock_client)

        gaps = [later - earlier for earlier, later in pairwise(send_times)]
        assert len(gaps) >= 3
        # Each edit waits for 100 characters it has not shown: the 41 that arrived
        # in flight plus 15 deltas of 4, which comes before the 1 s interval.
        assert gaps == [pytest.approx(15 * delta_seconds)] * len(gaps)

    @pytest.mark.asyncio
    async def test_replacement_landing_behind_a_same_length_snapshot_counts_it_pending(self) -> None:
        """A team snapshot that replaces the body during an edit counts in full toward the next edit."""
        mock_client = _make_matrix_client_mock()
        first_send_landed = asyncio.Event()
        streaming = ReplacementStreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10,
            min_char_update_interval=0.35,
            max_idle=10.0,
            visible_progress_callback=lambda _body, _trace: first_send_landed.set(),
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            if mock_client.room_send.await_count == 1:
                # The team's next snapshot replaces the body, at the same length, while this edit is in flight.
                streaming._update("abcdefghij")
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = "$team_snapshot"
            return mock_response

        mock_client.room_send.side_effect = room_send
        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        clock = 100.0

        with patch("mindroom.streaming.time.time", side_effect=lambda: clock):
            streaming._update("0123456789")
            _queue_delivery_request(delivery_queue)
            await first_send_landed.wait()

            # A progress request with no new text, past the minimum spacing, meets the 10-character threshold.
            clock = 100.4
            _queue_delivery_request(delivery_queue, progress_hint=True)
            await _finish_delivery(delivery_queue, delivery_task)

        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert bodies == ["0123456789", "abcdefghij"]

    @pytest.mark.asyncio
    async def test_tool_completion_during_an_edit_stays_pending(self) -> None:
        """A completion marker rewritten while an edit is in flight goes out with a later request."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_first_send_to_finish = asyncio.Event()
        first_send_landed = asyncio.Event()

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            if mock_client.room_send.await_count == 1:
                first_send_started.set()
                await allow_first_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = "$tool_completion"
            return mock_response

        mock_client.room_send.side_effect = room_send
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=1,
            min_char_update_interval=0.35,
            max_idle=10.0,
            show_tool_calls=True,
            visible_progress_callback=lambda _body, _trace: first_send_landed.set(),
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")
        tool = ToolExecution(
            tool_call_id="call-search_web",
            tool_name="search_web",
            tool_args={"q": "mindroom"},
            result="ok",
        )

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(call=tool.call)
            await first_send_started.wait()
            yield ToolCompleted(call=tool.call)

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        clock = 100.0

        with patch("mindroom.streaming.time.time", side_effect=lambda: clock):
            # The stream ends once the completion has rewritten the marker, while the first edit is in flight.
            await _consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue)
            clock = 100.2
            allow_first_send_to_finish.set()
            await first_send_landed.wait()

            # A later request with no new text delivers the rewrite once the window has passed.
            clock = 100.6
            _queue_delivery_request(delivery_queue, progress_hint=True)
            await _finish_delivery(delivery_queue, delivery_task)

        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert len(bodies) == 2
        assert "⏳" in bodies[0]
        assert "⏳" not in bodies[1]

    @pytest.mark.asyncio
    async def test_trace_only_change_during_an_edit_leaves_nothing_pending(self) -> None:
        """A tool-trace change with no new text, made while an edit is in flight, leaves no characters pending."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            show_tool_calls=False,
            **reply_hooks(),
        )
        streaming.event_id = "$stream_123"

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            _ = (args, kwargs)
            # A hidden tool's trace entry arrives, with no new text, while this edit is in flight.
            streaming.apply_tool_trace_snapshot([_call("search_web")])
            return nio.RoomSendResponse(event_id="$trace_only", room_id=streaming.room_id)

        mock_client.room_send.side_effect = room_send
        await push_stream_chunk(streaming, "Checking", mock_client)

        assert mock_client.room_send.await_count == 1
        assert streaming.tool_trace == [_call("search_web")]
        assert streaming.chars_since_last_update == 0

    @pytest.mark.asyncio
    async def test_stale_nonterminal_send_does_not_strand_newer_text(self) -> None:
        """Text that arrived while an edit was in flight stays pending until the throttle delivers it."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_first_send_to_finish = asyncio.Event()
        first_send_landed = asyncio.Event()
        second_yield_started = asyncio.Event()
        send_count = 0

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            nonlocal send_count
            _ = (args, kwargs)
            send_count += 1
            if send_count == 1:
                first_send_started.set()
                await allow_first_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = f"$stale_send_{send_count}"
            return mock_response

        mock_client.room_send.side_effect = room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_char_threshold=1,
            min_char_update_interval=0.35,
            max_idle=0.25,
            visible_progress_callback=lambda _body, _trace: first_send_landed.set(),
            **reply_hooks(),
        )
        streaming.last_update = float("-inf")

        async def response_stream() -> AsyncIterator[object]:
            yield "A"
            await first_send_started.wait()
            second_yield_started.set()
            yield "B"

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        clock = 100.0

        with patch("mindroom.streaming.time.time", side_effect=lambda: clock):
            consume_task = asyncio.create_task(
                _consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue),
            )
            await first_send_started.wait()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert second_yield_started.is_set()
            clock = 100.2
            allow_first_send_to_finish.set()
            await consume_task
            # The delivery owner records the landed edit before this wait returns.
            await first_send_landed.wait()

            # The edit that just landed restarts the throttle window, so the queued "B"
            # request waits, and only "B" is pending.
            assert streaming.last_update == pytest.approx(100.2)
            assert mock_client.room_send.call_count == 1
            assert streaming.chars_since_last_update == 1

            # A later request with no new text delivers it once the window has passed.
            clock = 100.6
            _queue_delivery_request(delivery_queue, progress_hint=True)
            await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert bodies == ["A", "AB"]

    @pytest.mark.asyncio
    async def test_boundary_refresh_initializes_stream_started_at(self) -> None:
        """Boundary-refresh sends should anchor the ramp window before later throttled edits."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$boundary_refresh_start"
        mock_client.room_send.return_value = mock_response
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming.accumulated_text = "hello"
        streaming.chars_since_last_update = len(streaming.accumulated_text)

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        delivery_queue.put_nowait(_DeliveryRequest(boundary_refresh=True))

        with patch("mindroom.streaming.time.time", return_value=101.0):
            await _finish_delivery(delivery_queue, delivery_task)

        assert streaming.stream_started_at == 101.0

    @pytest.mark.asyncio
    async def test_idle_flush_followed_by_small_chunk_does_not_double_emit(self) -> None:
        """An idle flush should reset the idle baseline before the next small chunk arrives."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming._send_content = AsyncMock(return_value=True)

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0]):
            await push_stream_chunk(streaming, "partial", mock_client)

        with patch("mindroom.streaming.time.time", return_value=100.3):
            await streaming._throttled_send(mock_client)

        assert streaming._send_content.await_count == 1

        with patch("mindroom.streaming.time.time", side_effect=[100.35, 100.35, 100.35]):
            await push_stream_chunk(streaming, "!", mock_client)

        assert streaming._send_content.await_count == 1

    @pytest.mark.asyncio
    async def test_idle_flush_does_not_fire_during_steady_streaming(self) -> None:
        """Small inter-delta gaps should not inflate edit cadence via the idle trigger."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=0.5,
            min_update_interval=0.5,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming._send_content = AsyncMock(return_value=True)

        clock = iter(100.0 + 0.03 * step for step in range(1, 80))
        with patch("mindroom.streaming.time.time", side_effect=lambda: next(clock)):
            for _ in range(20):
                await push_stream_chunk(streaming, "a", mock_client)

        assert streaming._send_content.await_count == 2

    @pytest.mark.asyncio
    async def test_idle_flush_triggers_after_delta_gap(self) -> None:
        """A single buffered chunk should flush once the idle gap exceeds max_idle."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming._send_content = AsyncMock(return_value=True)

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.05]):
            await push_stream_chunk(streaming, "partial", mock_client)

        assert streaming._send_content.await_count == 0
        assert streaming.last_delta_at == 100.0

        with patch("mindroom.streaming.time.time", return_value=100.3):
            await streaming._throttled_send(mock_client)

        assert streaming._send_content.await_count == 1
        assert streaming.chars_since_last_update == 0

    @pytest.mark.asyncio
    async def test_pre_tool_flush_does_not_hide_tool_marker_below_threshold(self) -> None:
        """A failed phase-boundary flush should preserve buffered chars so the marker can still surface."""
        mock_client = _make_matrix_client_mock()
        sent_bodies: list[str] = []
        send_results = iter((False,))

        async def deliver(_client: object, _room_id: str, content: dict[str, object]) -> DeliveredMatrixEvent:
            return DeliveredMatrixEvent(event_id="$final", content_sent=dict(content))

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=48,
            min_update_char_threshold=48,
            min_char_update_interval=0.0,
            max_idle=10.0,
            show_tool_calls=True,
            **FakeReplyRecords(send=deliver).hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0

        async def record_send(*args: object, **kwargs: object) -> bool:
            _ = (args, kwargs)
            sent_bodies.append(streaming.accumulated_text)
            return next(send_results)

        streaming._send_or_edit_message = AsyncMock(side_effect=record_send)

        async def response_stream() -> AsyncIterator[object]:
            yield "x" * 40
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-search_web",
                    tool_name="search_web",
                    tool_args={"q": "mindroom"},
                ).call,
            )

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0, 100.1, 100.1, 100.1]):
            await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)
        outcome = await streaming.finalize(mock_client)

        assert streaming._send_or_edit_message.await_count == 1
        assert sent_bodies[0].startswith("x" * 40)
        assert "search_web" in sent_bodies[0]
        # The terminal update the failed flush left owed still shows the marker.
        assert outcome.rendered_body is not None
        assert outcome.rendered_body.startswith("x" * 40)
        assert "search_web" in outcome.rendered_body

    @pytest.mark.asyncio
    async def test_idle_does_not_fire_below_min_char_interval(self) -> None:
        """Idle-triggered edits should still respect the anti-spam minimum interval floor."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.35,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming._send_content = AsyncMock(return_value=True)

        with patch("mindroom.streaming.time.time", side_effect=[100.0, 100.0]):
            await push_stream_chunk(streaming, "first", mock_client)

        with patch("mindroom.streaming.time.time", side_effect=[100.3, 100.3, 100.3]):
            await push_stream_chunk(streaming, " second", mock_client)

        assert streaming._send_content.await_count == 0

    @pytest.mark.asyncio
    async def test_progress_hint_uses_shorter_interval(self) -> None:
        """Tool progress hints should allow faster keepalive edits than steady-state interval."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$stream_progress_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            progress_update_interval=0.2,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.accumulated_text = "working"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await streaming._throttled_send(mock_client, progress_hint=False)
        assert mock_client.room_send.call_count == 0

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await streaming._throttled_send(mock_client, progress_hint=True)
        assert mock_client.room_send.call_count == 1

    @pytest.mark.asyncio
    async def test_progress_hint_can_update_existing_message_before_text(self) -> None:
        """Hidden tool calls should keep an existing thinking message visibly alive."""
        mock_client = _make_matrix_client_mock()

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            progress_update_interval=0.2,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0

        with (
            patch("mindroom.streaming.time.time", return_value=100.25),
            patch(
                "mindroom.streaming.edit_message_result",
                new=AsyncMock(
                    return_value=DeliveredMatrixEvent(
                        event_id="$existing_event",
                        content_sent={"body": _PROGRESS_PLACEHOLDER},
                    ),
                ),
            ) as mock_edit,
        ):
            await streaming._throttled_send(mock_client, progress_hint=True)

        assert mock_edit.await_count == 1
        edit_args = mock_edit.await_args.args
        assert edit_args[3]["body"].startswith(_PROGRESS_PLACEHOLDER)
        assert IN_PROGRESS_MARKER not in edit_args[3]["body"]

    @pytest.mark.asyncio
    async def test_progress_hint_creates_initial_message_on_cold_start(self) -> None:
        """Tool-first streams with hidden tool calls should create an initial placeholder message."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$cold_start_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            progress_update_interval=0.2,
            **reply_hooks(),
        )
        # No event_id set — simulates tool-first cold start
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await streaming._throttled_send(mock_client, progress_hint=True)

        assert mock_client.room_send.call_count == 1
        assert streaming.event_id == "$cold_start_1"
        sent_content = mock_client.room_send.call_args[1]["content"]
        assert sent_content["body"].startswith(_PROGRESS_PLACEHOLDER)
        assert IN_PROGRESS_MARKER not in sent_content["body"]

    @pytest.mark.asyncio
    async def test_placeholder_progress_hint_does_not_resend_after_commit(self) -> None:
        """Whitespace-only placeholder sends should advance throttle state after committing."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$placeholder_progress_1"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            progress_update_interval=0.2,
            show_tool_calls=False,
            **reply_hooks(),
        )
        streaming.accumulated_text = "\n\n"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await streaming._throttled_send(mock_client, progress_hint=True)
        with patch("mindroom.streaming.time.time", return_value=100.26):
            await streaming._throttled_send(mock_client, progress_hint=True)

        assert mock_client.room_send.call_count == 1

    @pytest.mark.asyncio
    async def test_finalize_strips_marker_from_placeholder_only_stream(self) -> None:
        """Finalize should edit out the in-progress marker even when no text was ever emitted."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$placeholder_msg"
        mock_client.room_send.return_value = mock_response
        mock_edit = AsyncMock(
            return_value=DeliveredMatrixEvent(
                event_id="$placeholder_msg",
                content_sent={"body": _PROGRESS_PLACEHOLDER},
            ),
        )

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=5.0,
            progress_update_interval=0.2,
            **FakeReplyRecords(edit=mock_edit).hooks(),
        )
        # Simulate cold-start: progress hint created the initial placeholder
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await streaming._throttled_send(mock_client, progress_hint=True)

        assert streaming.event_id == "$placeholder_msg"
        assert mock_client.room_send.call_count == 1

        # Verify the initial message has no in-progress marker (frontend shows animated indicator via stream_status)
        initial_content = mock_client.room_send.call_args[1]["content"]
        assert IN_PROGRESS_MARKER not in initial_content["body"]

        # Now finalize with no text ever emitted
        with patch("mindroom.streaming.edit_message_result", new=mock_edit):
            await streaming.finalize(mock_client)

        assert mock_edit.await_count == 1
        final_body = mock_edit.await_args.args[3]["body"]
        assert final_body == _PROGRESS_PLACEHOLDER
        assert IN_PROGRESS_MARKER not in final_body

    @pytest.mark.asyncio
    async def test_finalize_does_not_overwrite_existing_message_without_placeholder(self) -> None:
        """Finalize should not force a placeholder onto arbitrary existing messages."""
        mock_client = _make_matrix_client_mock()
        mock_edit = AsyncMock(
            return_value=DeliveredMatrixEvent(
                event_id="$existing_msg",
                content_sent={"body": _PROGRESS_PLACEHOLDER},
            ),
        )
        records = FakeReplyRecords(edit=mock_edit)

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **records.hooks(),
        )
        # Existing event from edit/ack flows, but no placeholder progress was sent.
        streaming.event_id = "$existing_msg"

        with patch("mindroom.streaming.edit_message_result", new=mock_edit):
            await streaming.finalize(mock_client)

        assert mock_edit.await_count == 0
        assert records.writes == []

    @pytest.mark.asyncio
    async def test_send_streaming_response_finalizes_adopted_placeholder_without_chunks(self) -> None:
        """Adopted thinking placeholders should still get a terminal edit when no text arrives."""
        mock_client = _make_matrix_client_mock()
        edited_contents: list[tuple[dict[str, object], str]] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            edited_contents.append((new_content, new_text))
            return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(new_content))

        async def empty_stream() -> AsyncIterator[str]:
            if False:
                yield ""
            return

        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            outcome = await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=empty_stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        event_id = outcome.last_physical_stream_event_id
        accumulated = outcome.rendered_body
        assert event_id == "$thinking_123"
        assert accumulated is not None
        assert len(edited_contents) == 1
        final_content, final_text = edited_contents[0]
        assert final_text == _PROGRESS_PLACEHOLDER
        assert final_content["body"] == _PROGRESS_PLACEHOLDER
        assert final_content[STREAM_STATUS_KEY] == STREAM_STATUS_COMPLETED
        assert "m.relates_to" not in final_content

    @pytest.mark.asyncio
    async def test_streaming_first_send_uses_resolved_thread_root(
        self,
        mock_helper_agent: AgentMatrixUser,
    ) -> None:
        """A streamed reply to a plain reply in a started thread keeps the original thread root on its first event."""

        async def response_stream() -> AsyncIterator[str]:
            yield "Hello from the original thread"

        sent_contents: list[dict[str, object]] = []
        config = self.config
        bot = make_test_agent_bot(
            mock_helper_agent,
            rooms=["!test:localhost"],
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
        install_runtime_journal_support(bot)
        bot.client = make_matrix_client_mock(user_id=mock_helper_agent.user_id)
        envelope = MessageEnvelope(
            source_event_id="$reply_plain:localhost",
            target=MessageTarget.resolve(
                room_id="!test:localhost",
                thread_id=None,
                reply_to_event_id="$reply_plain:localhost",
                thread_start_root_event_id="$thread_root:localhost",
            ),
            body="Continue",
            attachment_ids=(),
            mentioned_agents=(),
            agent_name="helper",
            origin=message_origin(
                sender_id="@user:localhost",
                requester_id="@user:localhost",
                source_kind=MESSAGE_SOURCE_KIND,
            ),
        )

        async def record_send(
            _client: object,
            _room_id: str,
            content: dict[str, object],
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            sent_contents.append(content)
            return DeliveredMatrixEvent(event_id="$stream_1", content_sent=dict(content))

        request = ResponseRequest(
            sources=ResponseSources(
                pending_event_ids=(envelope.source_event_id,),
                logical_source_event_ids=(envelope.source_event_id,),
            ),
            thread_history=[],
            prompt="Continue",
            user_id="@user:localhost",
            response_envelope=envelope,
            correlation_id="$request:localhost",
        )
        runner = unwrap_extracted_collaborator(bot._response_runner)
        with (
            patch("mindroom.delivery_gateway.send_frozen_outcome", new=record_send),
            patch_response_runner_module(
                stream_agent_response=MagicMock(return_value=response_stream()),
                should_use_streaming=AsyncMock(return_value=True),
                typing_indicator=_noop_typing_indicator,
            ),
        ):
            fate = await runner.generate_response(request)

        assert fate == Owned()
        # The reply's first streamed event answers the turn.
        reply = await bot._reply_runtime.store.replies.for_sources((envelope.source_event_id,))
        assert reply is not None
        assert reply.event_id == "$stream_1"
        assert sent_contents
        first_content = sent_contents[0]
        assert first_content["m.relates_to"]["rel_type"] == "m.thread"
        assert first_content["m.relates_to"]["event_id"] == "$thread_root:localhost"
        assert first_content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$reply_plain:localhost"

    @pytest.mark.asyncio
    async def test_streaming_target_syncs_scalar_fields_before_send(self) -> None:
        """Canonical target values must override stale scalar fields before delivery."""
        sent_messages: list[tuple[str, dict[str, object]]] = []
        target = MessageTarget.resolve(
            room_id="!canonical:localhost",
            thread_id="$thread:localhost",
            reply_to_event_id="$reply:localhost",
        )

        async def record_send(
            _client: object,
            room_id: str,
            content: dict[str, object],
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            sent_messages.append((room_id, content))
            return DeliveredMatrixEvent(event_id="$stream_1", content_sent=dict(content))

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=target,
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **FakeReplyRecords(send=record_send).hooks(),
        )

        assert streaming.room_id == "!canonical:localhost"
        assert streaming.thread_id == "$thread:localhost"
        assert streaming.reply_to_event_id == "$reply:localhost"

        await push_stream_chunk(streaming, "Hello world", AsyncMock())

        assert sent_messages
        room_id, content = sent_messages[0]
        assert room_id == "!canonical:localhost"
        assert isinstance(content["m.relates_to"], dict)
        assert content["m.relates_to"]["event_id"] == "$thread:localhost"
        assert content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$reply:localhost"

    @pytest.mark.asyncio
    async def test_chat_turn_does_not_block_on_repo_change(
        self,
        mock_helper_agent: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A missing knowledge snapshot must not block one streamed Matrix turn."""
        base_id = "repo_change_docs"
        bot = _make_bot_with_shared_knowledge(
            tmp_path=tmp_path,
            agent=mock_helper_agent,
            base_id=base_id,
        )
        mock_send_response = MagicMock()
        mock_send_response.__class__ = nio.RoomSendResponse
        mock_send_response.event_id = "$thinking"
        bot.client.room_send.return_value = mock_send_response
        pipeline_timing = DispatchPipelineTiming(source_event_id="$request", room_id="!test:localhost")

        async def fake_stream_agent_response(*args: object, **_kwargs: object) -> AsyncIterator[str]:
            transient_enrichment_items = args[0].transient_enrichment_items
            assert len(transient_enrichment_items) == 1
            assert (
                f"Knowledge base `{base_id}` is initializing and unavailable for semantic search this turn."
                in transient_enrichment_items[0].text
            )
            yield "stream chunk"

        async def fake_send_streaming_response(*args: object, **_kwargs: object) -> StreamTransportOutcome:
            response_stream = args[4]
            chunks = [str(chunk) async for chunk in response_stream]
            body = "".join(chunks)
            return StreamTransportOutcome(
                last_physical_stream_event_id="$response",
                rendered_body=body,
                visible_body_state="visible_body",
            )

        with (
            patch(
                "mindroom.delivery_gateway.send_streaming_response",
                new=AsyncMock(side_effect=fake_send_streaming_response),
            ) as send_streaming_response,
            patch_response_runner_module(
                should_use_streaming=AsyncMock(return_value=True),
                stream_agent_response=fake_stream_agent_response,
                typing_indicator=_noop_typing_indicator,
            ),
        ):
            fate = await asyncio.wait_for(
                bot._response_runner.generate_response(
                    ResponseRequest(
                        sources=ResponseSources(
                            pending_event_ids=("$event",),
                            logical_source_event_ids=("$event",),
                        ),
                        thread_history=[],
                        prompt="Please check the docs",
                        user_id="@user:localhost",
                        response_envelope=request_envelope(
                            room_id="!test:localhost",
                            reply_to_event_id="$event",
                            prompt="Please check the docs",
                            user_id="@user:localhost",
                        ),
                        pipeline_timing=pipeline_timing,
                    ),
                ),
                timeout=SETTLE_TIMEOUT_SECONDS,
            )

        assert fate == Owned()
        send_streaming_response.assert_awaited_once()
        assert "placeholder_sent" in pipeline_timing.marks
        assert "streaming_complete" in pipeline_timing.marks
        assert pipeline_timing.marks["placeholder_sent"] <= pipeline_timing.marks["streaming_complete"]

    @pytest.mark.asyncio
    async def test_fresh_turn_does_zero_freshness_work_on_request_path(
        self,
        mock_helper_agent: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A live turn should not call knowledge freshness lifecycle functions."""
        bot = _make_bot_with_shared_knowledge(
            tmp_path=tmp_path,
            agent=mock_helper_agent,
            base_id="fresh_turn_docs",
        )

        async def fake_stream_agent_response(*args: object, **_kwargs: object) -> AsyncIterator[str]:
            transient_enrichment_items = args[0].transient_enrichment_items
            assert len(transient_enrichment_items) == 1
            assert "Knowledge base `fresh_turn_docs` is initializing" in transient_enrichment_items[0].text
            yield "handled"

        with (
            patch(
                "mindroom.delivery_gateway.DeliveryGateway.deliver_final",
                new=AsyncMock(
                    return_value=FinalDeliveryOutcome(
                        ending=Completed(),
                        event_id="$response",
                        final_visible_body="handled",
                        is_visible_response=True,
                        delivery_kind="sent",
                    ),
                ),
            ) as deliver_final,
            patch(
                "mindroom.knowledge.git_source.GitKnowledgeSource.sync",
                new=AsyncMock(),
            ) as sync_git_source,
            patch(
                "mindroom.knowledge.manager.KnowledgeManager.reindex_all",
                new=AsyncMock(),
            ) as reindex_all,
            patch_response_runner_module(
                should_use_streaming=AsyncMock(return_value=False),
                stream_agent_response=fake_stream_agent_response,
                typing_indicator=_noop_typing_indicator,
            ),
        ):
            fate = await bot._response_runner.generate_response(
                ResponseRequest(
                    sources=ResponseSources(
                        pending_event_ids=("$event",),
                        logical_source_event_ids=("$event",),
                    ),
                    thread_history=[],
                    prompt="Please check the docs",
                    user_id="@user:localhost",
                    response_envelope=request_envelope(
                        room_id="!test:localhost",
                        reply_to_event_id="$event",
                        prompt="Please check the docs",
                        user_id="@user:localhost",
                    ),
                ),
            )

        assert fate == Owned()
        deliver_final.assert_awaited_once()
        assert sync_git_source.await_count == 0
        assert reindex_all.await_count == 0

    @pytest.mark.asyncio
    async def test_streamed_and_final_bodies_carry_no_in_progress_marker(self) -> None:
        """Neither the streamed nor the final message body carries the static in-progress marker."""
        # Create a mock client
        mock_client = _make_matrix_client_mock()
        mock_send_response = MagicMock()
        mock_send_response.__class__ = nio.RoomSendResponse
        mock_send_response.event_id = "$stream_123"
        mock_client.room_send.return_value = mock_send_response

        # Create streaming response
        config = self.config
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=config,
            runtime_paths=runtime_paths_for(config),
            **reply_hooks(),
        )

        # Stream some content
        await push_stream_chunk(streaming, "Hello world", mock_client)

        # The streamed body has no static in-progress marker; clients show progress from its stream status.
        first_call = mock_client.room_send.call_args_list[0]
        content = first_call[1]["content"]
        assert IN_PROGRESS_MARKER not in content["body"]
        assert "Hello world" in content["body"]

        # Finalize the message
        await streaming.finalize(mock_client)

        # Check the final message has no in-progress marker
        final_call = mock_client.room_send.call_args_list[-1]
        final_content = final_call[1]["content"]
        assert IN_PROGRESS_MARKER not in final_content["body"]
        assert "Hello world" in final_content["body"]

    @pytest.mark.asyncio
    async def test_process_shutdown_does_not_start_terminal_stream_edit(self) -> None:
        """Orderly teardown must not start fresh Matrix cleanup under a closing client."""
        mock_client = _make_matrix_client_mock()
        first_edit_finished = asyncio.Event()
        edited_texts: list[str] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            edited_texts.append(new_text)
            first_edit_finished.set()
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def blocked_stream() -> AsyncIterator[str]:
            yield "Partial answer"
            await asyncio.Event().wait()

        async def run_stream() -> None:
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=blocked_stream(),
                existing_event_id="$thinking_123",
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        inbox = InboxResponses(
            logger=MagicMock(),
            replies=MagicMock(),
            retry_approval_sources=MagicMock(),
            runtime=MagicMock(),
        )
        response_task = inbox.track_inbox_response(
            run_stream(),
            name="test_process_shutdown_stream",
            recovery_proof_ready=lambda: False,
            room_id="!room:example.org",
        )
        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            await asyncio.wait_for(first_edit_finished.wait(), timeout=1.0)
            completed = await inbox.drain_inbox_responses(
                cancel_after_seconds=0.25,
                shutdown_intent=ORDERLY_SHUTDOWN,
            )

        assert completed is False
        assert response_task.cancelled()
        assert len(edited_texts) == 1

    @pytest.mark.asyncio
    async def test_cancelled_stream_reports_existing_event_id_to_callback(self) -> None:
        """Cancellation should report the visible placeholder event ID immediately."""
        mock_client = _make_matrix_client_mock()
        visible_event_ids: list[str] = []

        async def cancelling_stream() -> AsyncIterator[str]:
            yield "Partial answer"
            raise asyncio.CancelledError

        with (
            patch(
                "mindroom.streaming.edit_message_result",
                new=AsyncMock(return_value=DeliveredMatrixEvent(event_id="$edit", content_sent={})),
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=cancelling_stream(),
                existing_event_id="$thinking_123",
                visible_event_id_callback=visible_event_ids.append,
                **reply_hooks(),
            )

        assert visible_event_ids == ["$thinking_123"]

    @pytest.mark.asyncio
    async def test_cancelled_stream_reports_new_event_id_to_callback(self) -> None:
        """Cancellation should report the first newly-created visible event ID."""
        mock_client = _make_matrix_client_mock()
        visible_event_ids: list[str] = []

        async def cancelling_stream() -> AsyncIterator[str]:
            yield "Partial answer"
            raise asyncio.CancelledError

        send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$stream-123", content_sent={}))
        edit = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$edit", content_sent={}))
        with (
            patch("mindroom.streaming.edit_message_result", new=edit),
            pytest.raises(asyncio.CancelledError),
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=cancelling_stream(),
                visible_event_id_callback=visible_event_ids.append,
                **FakeReplyRecords(send=send, edit=edit).hooks(),
            )

        assert visible_event_ids == ["$stream-123"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("chunks", "error_text"),
        [
            pytest.param(("Partial answer",), "model backend disconnected", id="after-text"),
            pytest.param((), "provider stream failed", id="before-any-text"),
        ],
    )
    async def test_stream_error_leaves_what_it_showed_to_its_span_exit(
        self,
        chunks: tuple[str, ...],
        error_text: str,
    ) -> None:
        """A stream failure raises with its error and writes no note over its partial text or placeholder.

        The reply's span exit ends the reply.
        """
        mock_client = _make_matrix_client_mock()
        edited_texts: list[str] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            edited_texts.append(new_text)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def failing_stream() -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk
            raise RuntimeError(error_text)

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match=error_text) as exc_info,
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=failing_stream(),
                existing_event_id="$thinking_123",
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert isinstance(exc_info.value.error, RuntimeError)
        assert str(exc_info.value.error) == error_text
        assert edited_texts == list(chunks)

    @pytest.mark.asyncio
    async def test_worker_progress_delivery_failure_raises_streaming_delivery_error(self) -> None:
        """Worker-progress delivery errors should follow the normal streaming error contract."""
        mock_client = _make_matrix_client_mock()

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            if "Preparing isolated worker" in new_text:
                msg = "edit blew up"
                raise RuntimeError(msg)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def stream() -> AsyncIterator[str]:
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
            await asyncio.sleep(0)
            yield "hello"

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match="edit blew up") as exc_info,
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert isinstance(exc_info.value.error, RuntimeError)
        assert str(exc_info.value.error) == "edit blew up"

    @pytest.mark.asyncio
    async def test_worker_progress_delivery_failure_stops_chunk_consumption_immediately(self) -> None:
        """A warmup delivery failure should cancel chunk consumption before later chunks are reached."""
        mock_client = _make_matrix_client_mock()
        later_chunk_reached = False
        edited_texts: list[str] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            edited_texts.append(new_text)
            if "Preparing isolated worker" in new_text:
                msg = "edit blew up"
                raise RuntimeError(msg)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def stream() -> AsyncIterator[str]:
            nonlocal later_chunk_reached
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
            await asyncio.sleep(0.2)
            later_chunk_reached = True
            yield "hello"

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match="edit blew up"),
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert later_chunk_reached is False
        assert all("hello" not in text for text in edited_texts)

    @pytest.mark.asyncio
    async def test_worker_progress_shutdown_timeout_does_not_fail_successful_stream(self) -> None:
        """A timed-out progress-drain shutdown is cleanup-only and must not fail a successful stream."""
        mock_client = _make_matrix_client_mock()

        async def record_send(
            _client: object,
            _room_id: str,
            content: dict[str, object],
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            return DeliveredMatrixEvent(event_id="$event123", content_sent=dict(content))

        async def lingering_drain(
            _client: object,
            _streaming: object,
            _queue: object,
            _pump: object,
        ) -> None:
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await asyncio.sleep(0.6)
                raise

        async def stream() -> AsyncIterator[str]:
            yield "hello"

        edit = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$edit123", content_sent={}))
        with (
            patch("mindroom.streaming.edit_message_result", new=edit),
            patch("mindroom.streaming._drain_worker_progress_events", new=lingering_drain),
        ):
            outcome = await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                **FakeReplyRecords(send=record_send, edit=edit).hooks(),
            )

        assert outcome.last_physical_stream_event_id == "$event123"
        assert outcome.failed is False
        assert outcome.rendered_body == "hello"

    @pytest.mark.asyncio
    async def test_worker_progress_delivery_failure_writes_no_undelivered_buffered_text(self) -> None:
        """A failed warmup edit ends the stream's writes: chunks buffered behind it never reach Matrix."""
        mock_client = _make_matrix_client_mock()
        warmup_edit_started = asyncio.Event()
        edited_texts: list[str] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            edited_texts.append(new_text)
            if "Preparing isolated worker" in new_text and "hello" not in new_text and "world" not in new_text:
                warmup_edit_started.set()
                await asyncio.sleep(0)
                msg = "edit blew up"
                raise RuntimeError(msg)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def stream() -> AsyncIterator[str]:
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
            await warmup_edit_started.wait()
            yield "hello"
            yield " world"

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match="edit blew up") as exc_info,
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                streaming_cls=_ImmediateStreamingResponse,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert str(exc_info.value.error) == "edit blew up"
        assert "Preparing isolated worker" in edited_texts[-1]
        assert all("hello" not in text and "world" not in text for text in edited_texts)

    @pytest.mark.asyncio
    async def test_late_delivery_failure_after_stream_completion_fails_without_finalizing(self) -> None:
        """A delivery failure surfaced only during shutdown fails the stream without sending its terminal update."""
        mock_client = _make_matrix_client_mock()
        stream_finished = asyncio.Event()

        edited_statuses: list[object] = []

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            _new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            await stream_finished.wait()
            edited_statuses.append(_new_content.get(STREAM_STATUS_KEY))
            if _new_content.get("io.mindroom.stream_status") == "streaming":
                msg = "late edit blew up"
                raise RuntimeError(msg)
            return DeliveredMatrixEvent(event_id="$terminal", content_sent={})

        async def stream() -> AsyncIterator[str]:
            yield "hello"
            stream_finished.set()

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match="late edit blew up") as exc_info,
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                streaming_cls=_ImmediateStreamingResponse,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert str(exc_info.value.error) == "late edit blew up"
        assert edited_statuses == [STREAM_STATUS_STREAMING]

    @pytest.mark.asyncio
    async def test_streaming_progress_edit_returning_none_is_not_committed_and_the_terminal_update_lands(self) -> None:
        """A progress edit Matrix fails is not a success, yet the stream goes on and its terminal update lands."""
        mock_client = _make_matrix_client_mock()

        edited: list[tuple[str, object]] = []
        edit_results = [None, DeliveredMatrixEvent(event_id="$terminal", content_sent={})]

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent | None:
            edited.append((new_text, new_content.get(STREAM_STATUS_KEY)))
            return edit_results.pop(0)

        async def stream() -> AsyncIterator[str]:
            yield "hello"

        records = FakeReplyRecords(edit=record_edit)
        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            outcome = await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                streaming_cls=_ImmediateStreamingResponse,
                **records.hooks(),
            )

        assert edited == [("hello", STREAM_STATUS_STREAMING), ("hello", STREAM_STATUS_COMPLETED)]
        # The failed edit never counts as delivered progress.
        assert [write.kind for write in records.writes] == ["progress", "terminal"]
        assert outcome.rendered_body == "hello"
        assert outcome.visible_body_state == "visible_body"
        assert not outcome.failed

    @pytest.mark.asyncio
    async def test_a_homeserver_blip_on_one_progress_edit_does_not_end_the_stream(self) -> None:
        """One progress edit lost to a homeserver restart is resent by the next one, and the answer still lands."""
        mock_client = _make_matrix_client_mock()

        edited: list[tuple[str, object]] = []
        edit_recorded = asyncio.Event()

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent | None:
            edited.append((new_text, new_content.get(STREAM_STATUS_KEY)))
            edit_recorded.set()
            if len(edited) == 1:
                # The homeserver is restarting: this edit does not land.
                return None
            return DeliveredMatrixEvent(event_id=f"$edit_{len(edited)}", content_sent=dict(new_content))

        async def wait_for_edits(count: int) -> None:
            async with asyncio.timeout(5):
                while len(edited) < count:
                    edit_recorded.clear()
                    await edit_recorded.wait()

        async def stream() -> AsyncIterator[str]:
            yield "Checking"
            await wait_for_edits(1)
            yield " the logs"
            await wait_for_edits(2)
            yield " now."
            await wait_for_edits(3)

        records = FakeReplyRecords(edit=record_edit)
        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            outcome = await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                streaming_cls=_ImmediateStreamingResponse,
                **records.hooks(),
            )

        assert edited == [
            ("Checking", STREAM_STATUS_STREAMING),
            # The next edit carries the whole reply again, so the failed one's text is not lost.
            ("Checking the logs", STREAM_STATUS_STREAMING),
            ("Checking the logs now.", STREAM_STATUS_STREAMING),
            ("Checking the logs now.", STREAM_STATUS_COMPLETED),
        ]
        delivered = [write.progress for write in records.writes if write.kind == "progress_delivered"]
        assert len(delivered) == 2
        assert outcome.rendered_body == "Checking the logs now."
        assert outcome.visible_body_state == "visible_body"
        assert not outcome.failed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("accepted", [True, False], ids=["landed", "failed"])
    async def test_progress_checkpoint_tracks_the_edit_that_landed(self, *, accepted: bool) -> None:
        """While edit A waits for Matrix, buffered B cannot change A's checkpoint or watermark."""
        client = _make_matrix_client_mock()
        entered = asyncio.Event()
        release = asyncio.Event()
        records = FakeReplyRecords()
        visible: list[str] = []
        sent_entry = _call("search_web")
        sent_state = {"steps": ["A"]}

        def note_visible(body: str, _trace: Sequence[ToolTraceEntry]) -> None:
            assert records.writes[-1].kind == "progress_delivered"
            assert streaming.committed_presentation().acknowledged_body == body
            visible.append(body)

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            event_id="$existing",
            placeholder_progress_sent=True,
            visible_progress_callback=note_visible,
            **records.hooks(),
        )
        live = LivePublisher(client=client, room_id=streaming.room_id, seq=7)
        streaming.live = live
        streaming.presentation_state = sent_state
        streaming.append_tool_trace(sent_entry)
        streaming._update("A")

        async def blocked_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            content: dict[str, Any],
            body: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent | None:
            assert body == "A"
            assert content[LIVE_CHECKPOINT_KEY] == {"sid": live.publisher_id, "seq": 7}
            entered.set()
            await release.wait()
            return DeliveredMatrixEvent(event_id="$edit", content_sent=content) if accepted else None

        with patch("mindroom.streaming.edit_message_result", new=blocked_edit):
            delivery = asyncio.create_task(streaming._send_or_edit_message(client))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                assert visible == []
                streaming._update(" then B")
                streaming.append_tool_trace(_call("lookup"))
                streaming.presentation_state = {"steps": ["A", "B"]}
                live.seq = 8
            finally:
                release.set()
                landed = await delivery

        assert landed is accepted
        outcome = streaming._committed_outcome(None)
        assert outcome.rendered_body == ("A" if accepted else "Thinking...")
        assert outcome.visible_body_state == ("visible_body" if accepted else "placeholder_only")
        assert streaming._committed_live_seq == (7 if accepted else -1)
        assert visible == (["A"] if accepted else [])
        assert streaming.accumulated_text == "A then B"
        assert streaming.chars_since_last_update == len(" then B" if accepted else "A then B")
        assert streaming.has_uncommitted_presentation()
        with pytest.raises(RuntimeError, match="suspension presentation was not acknowledged"):
            streaming.require_committed_presentation()
        # Neither the captured write-ahead trace nor the caller's state aliases the checkpoint.
        render_body(records.writes[0].progress.presentation)[1][0].tool_name = "changed after delivery"
        sent_state["steps"].append("changed after delivery")
        assert streaming.committed_presentation() == (
            StreamingPresentation("A", "A", (sent_entry,), {"steps": ["A"]}) if accepted else StreamingPresentation("")
        )

    @pytest.mark.asyncio
    async def test_empty_progress_completes_capture_without_a_write(self) -> None:
        """A boundary requesting capture of an empty buffer cannot strand the stream consumer."""
        client = _make_matrix_client_mock()
        records = FakeReplyRecords()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **records.hooks(),
        )
        streaming._update(" \n")
        completion = asyncio.get_running_loop().create_future()
        assert await streaming._send_or_edit_message(client, capture_completions=(completion,))
        assert completion.done()
        assert completion.result() is None
        assert records.writes == []
        assert streaming._acknowledged_progress is None

    @pytest.mark.asyncio
    async def test_drive_stream_delivery_preserves_oldest_prior_delta_at_for_idle_flush(self) -> None:
        """Merged requests must retain the oldest unsent delta so idle flush still fires."""
        mock_client = _make_matrix_client_mock()
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            update_interval=10.0,
            min_update_interval=10.0,
            interval_ramp_seconds=0.0,
            update_char_threshold=10_000,
            min_update_char_threshold=10_000,
            min_char_update_interval=0.0,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.event_id = "$existing_event"
        streaming.stream_started_at = 100.0
        streaming.last_update = 100.0
        streaming.last_delta_at = 105.0
        streaming.accumulated_text = "first second"
        streaming.chars_since_last_update = len(streaming.accumulated_text)
        streaming._send_content = AsyncMock(return_value=True)

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        delivery_queue.put_nowait(_DeliveryRequest(prior_delta_at=100.0))
        delivery_queue.put_nowait(_DeliveryRequest(prior_delta_at=105.0))

        with patch("mindroom.streaming.time.time", return_value=105.02):
            await _finish_delivery(delivery_queue, delivery_task)

        assert streaming._send_content.await_count == 1
        assert streaming.chars_since_last_update == 0

    @pytest.mark.asyncio
    async def test_force_refresh_merge_preserves_boundary_refresh_capture_completion(self) -> None:
        """Merged force-refresh sends must still resolve boundary-refresh capture waiters."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$merged_force_refresh"
        mock_client.room_send.return_value = mock_response

        streaming = ReplacementStreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming.accumulated_text = "latest body"
        streaming.chars_since_last_update = len(streaming.accumulated_text)

        capture_completion = asyncio.get_running_loop().create_future()
        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        delivery_queue.put_nowait(_DeliveryRequest(force_refresh=True))
        delivery_queue.put_nowait(
            _DeliveryRequest(boundary_refresh=True, capture_completion=capture_completion),
        )

        with patch("mindroom.streaming.time.time", return_value=101.0):
            await _finish_delivery(delivery_queue, delivery_task)

        assert capture_completion.done()
        assert capture_completion.result() is None
        assert streaming.last_boundary_refresh_at == 101.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("flush_succeeds", [False, True], ids=["failure", "success"])
    async def test_suspension_flush_controls_approval_handoff(self, flush_succeeds: bool) -> None:
        """Only an acknowledged latest ordered presentation may escape to approval."""
        mock_client = _make_matrix_client_mock()
        tool = ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={})
        marker, trace_entry = format_tool_started_event(tool.call, tool_index=1)
        assert trace_entry is not None
        pause = ResponsePausedForApproval(
            PausedAttempt(
                session_id="session-1",
                run_id="run-1",
                requirements=(RunRequirement(tool),),
                response_text=f"Before approval.\n\n{marker}",
                tool_trace=(trace_entry,),
                toolkit_owners={("general", "inspect"): "test_toolkit"},
            ),
        )
        recorded_force_flags: list[bool] = []

        class RecordingStreamingResponse(StreamingResponse):
            async def _send_or_edit_message(
                self,
                client: nio.AsyncClient,
                **kwargs: object,
            ) -> bool:
                recorded_force_flags.append(bool(kwargs.get("force_nonterminal_delivery")))
                return await super()._send_or_edit_message(client, **kwargs)

        async def pause_after_buffering_tool(
            _response_stream: AsyncIterator[object],
            streaming: StreamingResponse,
            _progress_task: asyncio.Task[None] | None,
            _delivery_task: asyncio.Task[None] | None,
            _delivery_queue: asyncio.Queue[object | None],
            _placeholder_ready: Callable[[], Awaitable[bool]] | None,
        ) -> None:
            streaming.accumulated_text = "Before approval."
            await streaming._send_or_edit_message(mock_client)
            recorded_force_flags.clear()
            streaming._append_tool_marker(marker)
            streaming.tool_trace.append(trace_entry)
            raise pause

        edit = AsyncMock(
            side_effect=[
                DeliveredMatrixEvent(event_id="$stream", content_sent={}),
                DeliveredMatrixEvent(event_id="$stream-edit", content_sent={}) if flush_succeeds else None,
            ],
        )

        async def run_stream() -> None:
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=_aiter(),
                existing_event_id="$stream",
                adopt_existing_placeholder=True,
                streaming_cls=RecordingStreamingResponse,
                **FakeReplyRecords(edit=edit).hooks(),
            )

        with (
            patch(
                "mindroom.streaming._consume_stream_with_progress_supervision",
                new=pause_after_buffering_tool,
            ),
            patch("mindroom.streaming.edit_message_result", new=edit),
        ):
            if flush_succeeds:
                with pytest.raises(ResponsePausedForApproval) as raised_pause:
                    await run_stream()
                assert raised_pause.value is pause
                assert pause.presentation is not None
                assert pause.presentation.response_text == f"Before approval.\n\n{marker}"
                assert pause.presentation.tool_trace == (trace_entry,)
            else:
                with pytest.raises(PausePresentationError) as raised_delivery:
                    await run_stream()
                assert "suspension" in str(raised_delivery.value.error).lower()
                assert pause.presentation is None

        assert recorded_force_flags == [True]
        assert edit.await_count == 2

    @pytest.mark.asyncio
    async def test_approval_pause_captures_canonical_and_rendered_interactive_bodies(self) -> None:
        """The continuation source and acknowledged suspension body must remain distinct."""
        mock_client = _make_matrix_client_mock()
        raw_interactive = (
            '```interactive\n{"question":"Choose","options":[{"emoji":"✅","label":"Yes","value":"yes"}]}\n```'
        )
        rendered_interactive = interactive.parse_and_format_interactive(
            raw_interactive,
            extract_mapping=True,
        ).formatted_text
        tool = ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={})
        marker, trace_entry = format_tool_started_event(tool.call, tool_index=1)
        assert trace_entry is not None
        pause = ResponsePausedForApproval(
            PausedAttempt(
                session_id="session-1",
                run_id="run-1",
                requirements=(RunRequirement(tool),),
                response_text=f"{raw_interactive}\n\n{marker}",
                tool_trace=(trace_entry,),
                toolkit_owners={("general", "inspect"): "test_toolkit"},
            ),
        )

        async def paused_stream() -> AsyncIterator[object]:
            yield StructuredStreamChunk(
                content=f"{raw_interactive}\n\n{marker}",
                tool_trace=[trace_entry],
            )
            raise pause

        edit = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$stream-edit", content_sent={}))
        with (
            patch("mindroom.streaming.edit_message_result", new=edit),
            pytest.raises(ResponsePausedForApproval) as raised_pause,
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=paused_stream(),
                existing_event_id="$stream",
                adopt_existing_placeholder=True,
                show_tool_calls=True,
                **FakeReplyRecords(edit=edit).hooks(),
            )

        assert raised_pause.value is pause
        assert pause.presentation is not None
        assert pause.presentation.response_text == f"{raw_interactive}\n\n{marker}"
        assert pause.presentation.acknowledged_body == f"{rendered_interactive}\n\n{marker}"
        assert pause.presentation.tool_trace == (trace_entry,)

    @pytest.mark.asyncio
    async def test_worker_progress_and_content_updates_do_not_overlap_edits(self) -> None:
        """Warmup refreshes and content refreshes should not edit the same event concurrently."""
        mock_client = _make_matrix_client_mock()
        first_warmup_edit_started = asyncio.Event()
        release_warmup_edit = asyncio.Event()
        max_in_flight = 0
        in_flight = 0

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                if "Preparing isolated worker" in new_text and "hello" not in new_text:
                    first_warmup_edit_started.set()
                    await release_warmup_edit.wait()
                return DeliveredMatrixEvent(event_id="$edit", content_sent={})
            finally:
                in_flight -= 1

        async def stream() -> AsyncIterator[str]:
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
            await first_warmup_edit_started.wait()
            asyncio.get_running_loop().call_later(0.05, release_warmup_edit.set)
            yield "hello"

        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                streaming_cls=_ImmediateStreamingResponse,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert max_in_flight == 1

    @pytest.mark.asyncio
    async def test_worker_cold_start_right_after_the_placeholder_is_shown(self) -> None:
        """A cold start reported just after a hidden tool's placeholder is shown, not dropped by the edit throttle."""
        placeholder_sent = asyncio.Event()
        notice_shown = asyncio.Event()

        async def record_send(
            _client: object,
            _room_id: str,
            content: dict[str, object],
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            placeholder_sent.set()
            return DeliveredMatrixEvent(event_id="$stream", content_sent=dict(content))

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            if "Preparing isolated worker" in new_text:
                notice_shown.set()
            return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(new_content))

        async def stream() -> AsyncIterator[object]:
            yield ToolStarted(call=ToolExecution(tool_call_id="call-shell", tool_name="shell", tool_args={}).call)
            await asyncio.wait_for(placeholder_sent.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            pump = get_worker_progress_pump()
            assert pump is not None
            pump.queue.put_nowait(
                WorkerProgressEvent(
                    tool_name="shell",
                    function_name="run",
                    progress=WorkerReadyProgress(
                        phase="cold_start",
                        worker_key="worker-a",
                        backend_name="docker",
                        elapsed_seconds=0.1,
                    ),
                ),
            )
            # Docker reports nothing more until the worker is ready, so a dropped notice never comes back.
            await asyncio.wait_for(notice_shown.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            yield "done"

        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=_make_matrix_client_mock(),
                target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=stream(),
                show_tool_calls=False,
                **FakeReplyRecords(send=record_send, edit=record_edit).hooks(),
            )

        assert notice_shown.is_set()

    @pytest.mark.asyncio
    async def test_worker_warmup_suffix_renders_and_clears_without_touching_accumulated_text(self) -> None:
        """Warmup notices should render as side-band text and disappear on ready."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_123"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming._warmup_state.apply_event(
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

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        content = mock_client.room_send.call_args.kwargs["content"]
        first_body = content["body"]
        assert first_body == "Thinking...\n\n⏳ Preparing isolated worker for `shell.run`..."
        assert (
            content["formatted_body"]
            == "<p>Thinking...</p>\n<p>⏳ Preparing isolated worker for <code>shell.run</code>...</p>"
        )
        assert streaming.accumulated_text == ""

        streaming.accumulated_text = "hello"
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="ready",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=8.0,
                ),
            ),
        )

        await streaming._send_or_edit_message(mock_client)

        second_content = mock_client.room_send.call_args.kwargs["content"]
        second_body = second_content.get("m.new_content", second_content)["body"]
        assert "Preparing isolated worker" not in second_body
        assert second_body.endswith("hello")
        assert streaming.accumulated_text == "hello"

    @pytest.mark.asyncio
    async def test_send_streaming_response_keeps_warmup_side_band_out_of_accumulated_text(self) -> None:
        """Returned accumulated text should never contain worker warmup notices."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_stream_123"
        mock_client.room_send.return_value = mock_response

        async def stream() -> AsyncIterator[str]:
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
            await asyncio.sleep(0)
            pump.queue.put_nowait(
                WorkerProgressEvent(
                    tool_name="shell",
                    function_name="run",
                    progress=WorkerReadyProgress(
                        phase="ready",
                        worker_key="worker-a",
                        backend_name="kubernetes",
                        elapsed_seconds=8.0,
                    ),
                ),
            )
            await asyncio.sleep(0.4)
            yield "x" * 300

        outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=mock_client,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            response_stream=stream(),
            **reply_hooks(),
        )

        assert outcome.last_physical_stream_event_id == "$warmup_stream_123"
        assert outcome.rendered_body == "x" * 300
        assert "Preparing isolated worker" not in outcome.rendered_body

    @pytest.mark.asyncio
    async def test_hidden_tool_mode_worker_warmup_uses_generic_copy(self) -> None:
        """Hidden-tool mode should never expose worker tool labels in warmup text."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_hidden_tools"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            show_tool_calls=False,
            **reply_hooks(),
        )
        for tool_name, function_name in (("shell", "run"), ("python", "execute")):
            streaming._warmup_state.apply_event(
                WorkerProgressEvent(
                    tool_name=tool_name,
                    function_name=function_name,
                    progress=WorkerReadyProgress(
                        phase="cold_start",
                        worker_key="worker-a",
                        backend_name="kubernetes",
                        elapsed_seconds=2.0,
                    ),
                ),
            )

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        body = mock_client.room_send.call_args.kwargs["content"]["body"]
        assert "Preparing isolated worker..." in body
        assert "shell.run" not in body
        assert "python.execute" not in body

    @pytest.mark.asyncio
    async def test_worker_warmup_suffix_renders_outside_partial_markdown(self) -> None:
        """Warmup notices should append outside partially open markdown blocks."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_markdown"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming.accumulated_text = "```python\nprint('hello')"
        streaming._warmup_state.apply_event(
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

        await streaming._send_or_edit_message(mock_client)

        content = mock_client.room_send.call_args.kwargs["content"]
        warmup_text = "⏳ Preparing isolated worker for `shell.run`..."
        assert content["body"].endswith(f"\n\n{warmup_text}")
        assert "<pre><code" in content["formatted_body"]
        expected_html = "<p>⏳ Preparing isolated worker for <code>shell.run</code>...</p>"
        assert content["formatted_body"].endswith(expected_html)
        assert content["formatted_body"].rfind(expected_html) > content["formatted_body"].rfind("</pre>")

    @pytest.mark.asyncio
    async def test_worker_warmup_visible_body_uses_canonical_matrix_body(self) -> None:
        """Warmup metadata should preserve the canonical Matrix body, not the pre-mention display text."""
        mock_client = _make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", "@mindroom_helper:localhost")
        room.add_member(room.own_user_id, None, None)
        mock_client.rooms[room.room_id] = room
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_visible_body"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming.accumulated_text = "Ping @helper now"
        streaming._warmup_state.apply_event(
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

        await streaming._send_or_edit_message(mock_client)

        content = mock_client.room_send.call_args.kwargs["content"]
        assert content["body"].startswith("Ping @mindroom_helper:localhost now")
        assert content[STREAM_VISIBLE_BODY_KEY] == "Ping @mindroom_helper:localhost now"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("terminal_kind", "expected_texts_after_warmup"),
        [("cancel", []), ("complete", [_PROGRESS_PLACEHOLDER])],
    )
    async def test_send_streaming_response_terminal_update_ignores_late_progress(
        self,
        terminal_kind: str,
        expected_texts_after_warmup: list[str],
    ) -> None:
        """Late worker progress after terminal shutdown must not re-add the warmup suffix.

        A completed stream's terminal update drops the suffix; a cancelled stream writes nothing after it.
        """
        mock_client = _make_matrix_client_mock()
        captured_texts: list[str] = []
        late_event_done = threading.Event()
        late_event_thread: threading.Thread | None = None

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            captured_texts.append(new_text)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def wait_for_edit_count(expected_count: int) -> None:
            for _ in range(200):
                if len(captured_texts) >= expected_count:
                    return
                await asyncio.sleep(0.001)
            msg = f"Timed out waiting for {expected_count} edits"
            raise AssertionError(msg)

        async def stream() -> AsyncIterator[str]:
            nonlocal late_event_thread
            if False:
                yield ""
            pump = get_worker_progress_pump()
            assert pump is not None

            def emit_late_progress() -> None:
                pump.shutdown.wait(timeout=1.0)
                pump.loop.call_soon_threadsafe(
                    pump.queue.put_nowait,
                    WorkerProgressEvent(
                        tool_name="shell",
                        function_name="run",
                        progress=WorkerReadyProgress(
                            phase="waiting",
                            worker_key="worker-a",
                            backend_name="kubernetes",
                            elapsed_seconds=9.0,
                        ),
                    ),
                )
                late_event_done.set()

            late_event_thread = threading.Thread(target=emit_late_progress, daemon=True)
            late_event_thread.start()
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
            await wait_for_edit_count(1)
            if terminal_kind == "cancel":
                raise asyncio.CancelledError
            return

        with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
            if terminal_kind == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await send_streaming_response(
                        provenance=UNRESTRICTED_OUTPUT,
                        client=mock_client,
                        target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                        config=self.config,
                        runtime_paths=runtime_paths_for(self.config),
                        response_stream=stream(),
                        existing_event_id="$thinking_123",
                        adopt_existing_placeholder=True,
                        **FakeReplyRecords(edit=record_edit).hooks(),
                    )
            else:
                await send_streaming_response(
                    provenance=UNRESTRICTED_OUTPUT,
                    client=mock_client,
                    target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                    config=self.config,
                    runtime_paths=runtime_paths_for(self.config),
                    response_stream=stream(),
                    existing_event_id="$thinking_123",
                    adopt_existing_placeholder=True,
                    **FakeReplyRecords(edit=record_edit).hooks(),
                )

        assert late_event_thread is not None
        late_event_thread.join(timeout=1.0)
        assert late_event_done.is_set()
        await asyncio.sleep(0.05)

        assert "Preparing isolated worker" in captured_texts[0]
        assert captured_texts[1:] == expected_texts_after_warmup

    @pytest.mark.asyncio
    async def test_send_streaming_response_error_update_ignores_late_progress(self) -> None:
        """Late worker progress after an error writes nothing: the failure's span exit ends the reply."""
        mock_client = _make_matrix_client_mock()
        captured_texts: list[str] = []
        late_event_done = threading.Event()
        late_event_thread: threading.Thread | None = None

        async def record_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            _new_content: dict[str, object],
            new_text: str,
            **_kwargs: object,
        ) -> DeliveredMatrixEvent:
            captured_texts.append(new_text)
            return DeliveredMatrixEvent(event_id="$edit", content_sent={})

        async def wait_for_edit_count(expected_count: int) -> None:
            for _ in range(200):
                if len(captured_texts) >= expected_count:
                    return
                await asyncio.sleep(0.001)
            msg = f"Timed out waiting for {expected_count} edits"
            raise AssertionError(msg)

        async def failing_stream() -> AsyncIterator[str]:
            nonlocal late_event_thread
            if False:
                yield ""
            pump = get_worker_progress_pump()
            assert pump is not None

            def emit_late_progress() -> None:
                pump.shutdown.wait(timeout=1.0)
                pump.loop.call_soon_threadsafe(
                    pump.queue.put_nowait,
                    WorkerProgressEvent(
                        tool_name="shell",
                        function_name="run",
                        progress=WorkerReadyProgress(
                            phase="waiting",
                            worker_key="worker-a",
                            backend_name="kubernetes",
                            elapsed_seconds=9.0,
                        ),
                    ),
                )
                late_event_done.set()

            late_event_thread = threading.Thread(target=emit_late_progress, daemon=True)
            late_event_thread.start()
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
            await wait_for_edit_count(1)
            msg = "worker failed"
            raise RuntimeError(msg)

        with (
            patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)),
            pytest.raises(StreamingDeliveryError, match="worker failed"),
        ):
            await send_streaming_response(
                provenance=UNRESTRICTED_OUTPUT,
                client=mock_client,
                target=MessageTarget.resolve("!test:localhost", None, "$original_123", room_mode=True),
                config=self.config,
                runtime_paths=runtime_paths_for(self.config),
                response_stream=failing_stream(),
                existing_event_id="$thinking_123",
                adopt_existing_placeholder=True,
                **FakeReplyRecords(edit=record_edit).hooks(),
            )

        assert late_event_thread is not None
        late_event_thread.join(timeout=1.0)
        assert late_event_done.is_set()
        await asyncio.sleep(0.05)

        assert len(captured_texts) == 1
        assert "Preparing isolated worker" in captured_texts[0]

    @pytest.mark.asyncio
    async def test_worker_warmup_coalesces_parallel_calls_on_same_worker_key(self) -> None:
        """Multiple tool calls sharing one worker should render as one warmup line."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_same_worker"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        for tool_name, function_name in (("shell", "run"), ("python", "execute")):
            streaming._warmup_state.apply_event(
                WorkerProgressEvent(
                    tool_name=tool_name,
                    function_name=function_name,
                    progress=WorkerReadyProgress(
                        phase="waiting",
                        worker_key="worker-a",
                        backend_name="kubernetes",
                        elapsed_seconds=10.0,
                    ),
                ),
            )

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        content = mock_client.room_send.call_args.kwargs["content"]
        body = content["body"]
        assert body == "Thinking...\n\n⏳ Preparing isolated worker for `shell.run`, `python.execute`... 10s elapsed."
        assert (
            content["formatted_body"]
            == "<p>Thinking...</p>\n<p>⏳ Preparing isolated worker for <code>shell.run</code>, <code>python.execute</code>... 10s elapsed.</p>"
        )

    @pytest.mark.asyncio
    async def test_worker_warmup_renders_multiple_lines_for_distinct_workers(self) -> None:
        """Distinct warming workers should each render their own status line."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_two_workers"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        for worker_key, tool_name in (("worker-a", "shell"), ("worker-b", "python")):
            streaming._warmup_state.apply_event(
                WorkerProgressEvent(
                    tool_name=tool_name,
                    function_name="run" if tool_name == "shell" else "execute",
                    progress=WorkerReadyProgress(
                        phase="waiting",
                        worker_key=worker_key,
                        backend_name="kubernetes",
                        elapsed_seconds=10.0,
                    ),
                ),
            )

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        body = mock_client.room_send.call_args.kwargs["content"]["body"]
        assert body.count("Preparing isolated worker") == 2

    @pytest.mark.asyncio
    async def test_worker_warmup_retry_clears_stale_failure_notice_before_text(self) -> None:
        """A new retry should replace the old failed notice for the same tool before normal text arrives."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_retry"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="failed",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=4.0,
                    error="boom",
                ),
            ),
        )
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="cold_start",
                    worker_key="worker-b",
                    backend_name="kubernetes",
                    elapsed_seconds=1.0,
                ),
            ),
        )

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        body = mock_client.room_send.call_args.kwargs["content"]["body"]
        assert "Preparing isolated worker" in body
        assert "Worker startup failed" not in body

    @pytest.mark.asyncio
    async def test_worker_warmup_failed_status_renders_exact_visible_copy(self) -> None:
        """Visible failed warmups should pin exact plain-text and HTML formatting."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_failed_visible"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            **reply_hooks(),
        )
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="failed",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=1.0,
                    error="intentional example",
                ),
            ),
        )

        await streaming._send_or_edit_message(mock_client, allow_empty_progress=True)

        content = mock_client.room_send.call_args.kwargs["content"]
        assert content["body"] == "Thinking...\n\n⚠️ Worker startup failed for `shell.run`: intentional example."
        assert (
            content["formatted_body"]
            == "<p>Thinking...</p>\n<p>⚠️ Worker startup failed for <code>shell.run</code>: intentional example.</p>"
        )

    @pytest.mark.asyncio
    async def test_worker_warmup_failure_notice_clears_before_visible_tool_start(self) -> None:
        """A visible tool-start marker should clear stale worker failure suffixes before sending."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_tool_start"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            show_tool_calls=True,
            **reply_hooks(),
        )
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="failed",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=4.0,
                    error="boom",
                ),
            ),
        )

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)
        await streaming.finalize(mock_client)

        assert mock_client.room_send.call_count == 2
        first_body = _shown_body(mock_client.room_send.call_args_list[0].kwargs["content"])
        assert "save_file" in first_body
        assert "Worker startup failed" not in first_body

    @pytest.mark.asyncio
    async def test_worker_warmup_failure_notice_clears_before_hidden_tool_start(self) -> None:
        """A hidden tool-start keepalive should drop stale worker failure suffixes before sending."""
        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$warmup_hidden_tool_start"
        mock_client.room_send.return_value = mock_response

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            show_tool_calls=False,
            progress_update_interval=0.0,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="failed",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=4.0,
                    error="boom",
                ),
            ),
        )

        async def response_stream() -> AsyncIterator[object]:
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        with patch("mindroom.streaming.time.time", return_value=100.25):
            await _consume_streaming_chunks_for_test(mock_client, response_stream(), streaming)
        await streaming.finalize(mock_client)

        assert mock_client.room_send.call_count == 2
        first_body = _shown_body(mock_client.room_send.call_args_list[0].kwargs["content"])
        assert first_body == "Thinking..."

    @pytest.mark.asyncio
    async def test_hidden_tool_start_force_refresh_clears_inflight_warmup_failure(self) -> None:
        """A hidden tool start should correct an in-flight failed warmup notice immediately."""
        mock_client = _make_matrix_client_mock()
        first_send_started = asyncio.Event()
        allow_first_send_to_finish = asyncio.Event()
        send_count = 0

        async def room_send(*args: object, **kwargs: object) -> nio.RoomSendResponse:
            nonlocal send_count
            _ = (args, kwargs)
            send_count += 1
            if send_count == 1:
                first_send_started.set()
                await allow_first_send_to_finish.wait()
            mock_response = MagicMock()
            mock_response.__class__ = nio.RoomSendResponse
            mock_response.event_id = f"$warmup_hidden_refresh_{send_count}"
            return mock_response

        mock_client.room_send.side_effect = room_send

        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$original_123"),
            config=self.config,
            runtime_paths=runtime_paths_for(self.config),
            show_tool_calls=False,
            update_interval=10.0,
            min_update_interval=10.0,
            progress_update_interval=10.0,
            min_char_update_interval=0.35,
            max_idle=0.25,
            **reply_hooks(),
        )
        streaming.last_update = 100.0
        streaming.stream_started_at = 100.0
        streaming._warmup_state.apply_event(
            WorkerProgressEvent(
                tool_name="shell",
                function_name="run",
                progress=WorkerReadyProgress(
                    phase="failed",
                    worker_key="worker-a",
                    backend_name="kubernetes",
                    elapsed_seconds=4.0,
                    error="boom",
                ),
            ),
        )

        delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
        delivery_task = asyncio.create_task(_drive_stream_delivery(mock_client, streaming, delivery_queue))
        delivery_queue.put_nowait(_DeliveryRequest(force_refresh=True, allow_empty_progress=True))

        async def response_stream() -> AsyncIterator[object]:
            await first_send_started.wait()
            yield ToolStarted(
                call=ToolExecution(
                    tool_call_id="call-save_file",
                    tool_name="save_file",
                    tool_args={"file": "a.py"},
                ).call,
            )

        streaming_times = iter([100.1, 100.2, 100.3])
        with patch("mindroom.streaming.time.time", side_effect=lambda: next(streaming_times, 100.3)):
            consume_task = asyncio.create_task(
                _consume_streaming_chunks_impl(response_stream(), streaming, delivery_queue),
            )
            await first_send_started.wait()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            allow_first_send_to_finish.set()
            await consume_task
            await _finish_delivery(delivery_queue, delivery_task)

        assert mock_client.room_send.call_count == 2
        bodies = [_shown_body(call.kwargs["content"]) for call in mock_client.room_send.call_args_list]
        assert "Worker startup failed" in bodies[0]
        assert bodies[1] == "Thinking..."


class TestStreamingConfig:
    """Tests for StreamingConfig and its wiring into send_streaming_response."""

    def test_streaming_config_defaults_match_hardcoded(self) -> None:
        """StreamingConfig defaults must match StreamingResponse dataclass field defaults."""
        sc = StreamingConfig()
        sr = StreamingResponse.__dataclass_fields__
        assert sc.update_interval == sr["update_interval"].default
        assert sc.min_update_interval == sr["min_update_interval"].default
        assert sc.interval_ramp_seconds == sr["interval_ramp_seconds"].default
        assert sc.max_idle == sr["max_idle"].default

    @pytest.mark.asyncio
    async def test_streaming_config_applied(self, tmp_path: Path) -> None:
        """Custom StreamingConfig values should propagate to the StreamingResponse instance."""
        sc = StreamingConfig(update_interval=2.0, min_update_interval=0.3, interval_ramp_seconds=10.0, max_idle=0.7)
        config = Config(
            agents={"a": AgentConfig(display_name="A", rooms=["!r:localhost"])},
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            router=RouterConfig(model="default"),
            defaults={"streaming": sc.model_dump()},
        )
        runtime_paths = test_runtime_paths(tmp_path)
        config = bind_runtime_paths(config, runtime_paths)

        mock_client = _make_matrix_client_mock()
        mock_response = MagicMock()
        mock_response.__class__ = nio.RoomSendResponse
        mock_response.event_id = "$cfg_test"
        mock_client.room_send.return_value = mock_response

        async def empty_stream() -> AsyncIterator[str]:
            yield "hello"

        captured: list[StreamingResponse] = []

        class CapturingStreamingResponse(StreamingResponse):
            def __init__(self, **kwargs: object) -> None:
                super().__init__(**kwargs)
                captured.append(self)

        outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=mock_client,
            target=MessageTarget.resolve("!r:localhost", None, "$orig", room_mode=True),
            config=config,
            runtime_paths=runtime_paths,
            response_stream=empty_stream(),
            streaming_cls=CapturingStreamingResponse,
            **reply_hooks(),
        )

        event_id = outcome.last_physical_stream_event_id
        text = outcome.rendered_body
        assert event_id == "$cfg_test"
        assert text is not None
        assert text == "hello"
        assert len(captured) == 1
        sr = captured[0]
        assert sr.update_interval == 2.0
        assert sr.min_update_interval == 0.3
        assert sr.interval_ramp_seconds == 10.0
        assert sr.max_idle == 0.7

    def test_streaming_config_partial_override(self) -> None:
        """Setting only update_interval via Config should keep other fields at defaults."""
        config = Config(
            agents={"a": AgentConfig(display_name="A", rooms=["!r:localhost"])},
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            router=RouterConfig(model="default"),
            defaults={"streaming": {"update_interval": 2.0}},
        )
        sc = config.defaults.streaming
        assert sc.update_interval == 2.0
        assert sc.min_update_interval == 0.5
        assert sc.interval_ramp_seconds == 15.0
        assert sc.max_idle == 2.0

    def test_streaming_config_validation(self) -> None:
        """Reject invalid values: update_interval <= 0, min_update_interval <= 0, interval_ramp_seconds < 0."""
        with pytest.raises(ValueError, match="greater than 0"):
            StreamingConfig(update_interval=0)
        with pytest.raises(ValueError, match="greater than 0"):
            StreamingConfig(update_interval=-1)
        with pytest.raises(ValueError, match="greater than 0"):
            StreamingConfig(min_update_interval=0)
        with pytest.raises(ValueError, match="greater than 0"):
            StreamingConfig(min_update_interval=-0.5)
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            StreamingConfig(interval_ramp_seconds=-1)
        with pytest.raises(ValidationError, match="greater than 0"):
            StreamingConfig(max_idle=0)
        with pytest.raises(ValidationError, match="greater than 0"):
            StreamingConfig(max_idle=-0.25)
        # interval_ramp_seconds=0 should be valid (disables ramp)
        sc = StreamingConfig(interval_ramp_seconds=0)
        assert sc.interval_ramp_seconds == 0


class TestTerminalEditDurability:
    """The edit that carries a streamed answer goes through the reply's records."""

    @pytest.mark.asyncio
    async def test_a_completed_stream_edits_through_the_durable_sender(self, tmp_path: Path) -> None:
        """The last edit of a finished stream is what made the answer visible.

        Nothing else delivers it, so if this edit is not recorded the answer
        has no durable existence and a crash loses it silently.
        """
        delivered = DeliveredMatrixEvent(event_id="$visible", content_sent={"body": "the answer"})
        records = FakeReplyRecords(edit=AsyncMock(return_value=delivered))
        config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$root"),
            config=config,
            runtime_paths=runtime_paths_for(config),
            **records.hooks(),
        )
        streaming.event_id = "$visible"
        streaming.accumulated_text = "the answer"

        with patch("mindroom.streaming.edit_message_result", AsyncMock(return_value=delivered)) as direct:
            await streaming.finalize(AsyncMock())

        [terminal] = records.writes
        assert (terminal.kind, terminal.event_id) == ("terminal", "$visible"), (
            "a completed stream's terminal edit bypassed the durable sender"
        )
        direct.assert_not_awaited()


class TestStreamTransportStopsWithItsMembership:
    """Direct transport must not keep writing into a membership that has ended.

    A progressive edit is not a turn's answer and never reaches the outbox, so
    the durable refusal that protects the terminal delivery does not protect
    it. Without a gate, a turn that began before a fence keeps editing into a
    conversation the fence deleted for as long as the model produces text.
    """

    @staticmethod
    def _streaming(
        tmp_path: Path,
        *,
        membership_is_current: bool,
        records: FakeReplyRecords | None = None,
    ) -> StreamingResponse:
        """Return one stream already showing a message, under a live or ended membership."""
        config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
        streaming = StreamingResponse(
            provenance=UNRESTRICTED_OUTPUT,
            target=MessageTarget.resolve("!test:localhost", None, "$root"),
            config=config,
            runtime_paths=runtime_paths_for(config),
            transport_is_current=AsyncMock(return_value=membership_is_current),
            **(records if records is not None else FakeReplyRecords()).hooks(),
        )
        streaming.accumulated_text = "half an answer"
        return streaming

    @pytest.mark.asyncio
    async def test_a_progressive_edit_stops_once_the_membership_ended(self, tmp_path: Path) -> None:
        """The edit the fence invalidated must never leave this process.

        Stopping is not failing, and it is not trying either: a failed edit is
        retried by the next one, and an edit that raises fails the stream,
        whose notice would be one more direct write into the room the bot has left.
        """
        streaming = self._streaming(tmp_path, membership_is_current=False)
        streaming.event_id = "$visible"

        with patch("mindroom.streaming.edit_message_result", AsyncMock()) as direct:
            handled = await streaming._send_or_edit_message(AsyncMock())

        assert handled
        direct.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_placeholder_send_stops_once_the_membership_ended(self, tmp_path: Path) -> None:
        """A stream that has not sent anything yet must not start now either."""
        records = FakeReplyRecords(send=AsyncMock())
        streaming = self._streaming(tmp_path, membership_is_current=False, records=records)

        handled = await streaming._send_or_edit_message(AsyncMock())

        assert handled
        assert streaming.event_id is None
        assert records.writes == []

    @pytest.mark.asyncio
    async def test_a_progressive_edit_under_a_live_membership_still_goes_out(self, tmp_path: Path) -> None:
        """The gate must only stop the case it exists for."""
        delivered = SimpleNamespace(event_id="$visible", content_sent={"body": "half an answer"})
        streaming = self._streaming(tmp_path, membership_is_current=True)
        streaming.event_id = "$visible"

        with patch("mindroom.streaming.edit_message_result", AsyncMock(return_value=delivered)) as direct:
            sent = await streaming._send_or_edit_message(AsyncMock())

        assert sent
        direct.assert_awaited()

    @pytest.mark.asyncio
    async def test_a_terminal_edit_is_not_gated_by_the_membership(self, tmp_path: Path) -> None:
        """The answer's own edit is the outbox's to refuse, not this gate's.

        The outbox knows the difference between refusing an answer and
        stranding one the homeserver may already hold; this gate does not, and
        blocking an attempted row's retry here would leave that answer visible
        and permanently unacknowledged.
        """
        delivered = DeliveredMatrixEvent(event_id="$visible", content_sent={"body": "the answer"})
        records = FakeReplyRecords(edit=AsyncMock(return_value=delivered))
        streaming = self._streaming(tmp_path, membership_is_current=False, records=records)
        streaming.event_id = "$visible"
        streaming.accumulated_text = "the answer"

        with patch("mindroom.streaming.edit_message_result", AsyncMock()) as direct:
            await streaming.finalize(AsyncMock())

        assert [write.kind for write in records.writes] == ["terminal"]
        direct.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_final_transform_shapes_the_terminal_payload_not_a_later_edit(tmp_path: Path) -> None:
    """The transform runs before the terminal payload, so no second edit is owed.

    Applying it afterwards meant editing the message again, outside the outbox
    and after the durable row was acknowledged: the row held the raw answer
    while the room showed the transformed one, and a crash between the two left
    the room raw for good. Running it here makes the frozen payload and the
    visible body the same text by construction.
    """
    transformed: list[str] = []

    async def transform(response_text: str) -> str:
        transformed.append(response_text)
        return f"{response_text} (transformed)"

    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        final_text_transform=transform,
        **reply_hooks(),
    )
    streaming.accumulated_text = "raw answer"

    prepared = await streaming._prepare_delivery_async(
        is_final=True,
        allow_empty_progress=False,
    )

    assert transformed == ["raw answer"]
    assert prepared is not None
    # Every derived field follows the transformed text, with nothing rebuilt.
    assert "transformed" in prepared.content["body"]
    assert "transformed" in prepared.display_text


@pytest.mark.asyncio
async def test_a_progressive_payload_is_never_transformed(tmp_path: Path) -> None:
    """Only the answer is transformed; in-flight frames are transport."""
    calls: list[str] = []

    async def transform(response_text: str) -> str:
        calls.append(response_text)
        return "should not be used"

    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        final_text_transform=transform,
        **reply_hooks(),
    )
    streaming.accumulated_text = "partial"

    prepared = await streaming._prepare_delivery_async(
        is_final=False,
        allow_empty_progress=True,
    )

    assert calls == []
    assert prepared is not None
    assert "should not be used" not in prepared.content["body"]


@pytest.mark.asyncio
async def test_a_failing_final_transform_still_delivers_the_streamed_answer(tmp_path: Path) -> None:
    """Shaping the answer is an improvement, not a precondition for sending it.

    The streamed text is already correct and already on screen by this point. A
    transform that raises must therefore cost nothing but the shaping -- the
    terminal payload falls back to what the stream produced, rather than the
    turn delivering nothing at all.
    """

    async def failing_transform(response_text: str) -> str:
        del response_text
        msg = "hook exploded"
        raise RuntimeError(msg)

    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        final_text_transform=failing_transform,
        **reply_hooks(),
    )
    streaming.accumulated_text = "the streamed answer"

    prepared = await streaming._prepare_delivery_async(
        is_final=True,
        allow_empty_progress=False,
    )

    assert prepared is not None
    assert "the streamed answer" in prepared.content["body"]


def _sending_client_mock() -> AsyncMock:
    client = _make_matrix_client_mock()
    client.room_send.return_value = MagicMock(spec=nio.RoomSendResponse, event_id="$stream-1")
    return client


def _tool_pair(call_id: str, tool_name: str) -> list[object]:
    return [
        ToolStarted(ToolExecution(tool_call_id=call_id, tool_name=tool_name, tool_args={}).call),
        ToolCompleted(ToolExecution(tool_call_id=call_id, tool_name=tool_name, result="ok").call),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "expected_body", "expected_at", "expected_body_line", "expected_hidden"),
    [
        pytest.param(
            [*_tool_pair("call-1", "read_file"), *_tool_pair("call-2", "shell"), TextDelta("Done!")],
            "Done!",
            [0, 0],
            [0, 0],
            "Done!",
            id="leading-tools",
        ),
        pytest.param(
            [
                TextDelta("Checking."),
                *_tool_pair("call-1", "read_file"),
                *_tool_pair("call-2", "shell"),
                TextDelta("Found it."),
            ],
            "Checking.\n\nFound it.",
            [1, 1],
            [2, 2],
            "Checking.\n\nFound it.",
            id="between-paragraphs",
        ),
        pytest.param(
            [*_tool_pair("call-1", "read_file"), TextDelta("\nFound it.")],
            "Found it.",
            [0],
            [0],
            "\nFound it.",
            id="leading-lf-after-marker",
        ),
        pytest.param(
            [*_tool_pair("call-1", "read_file"), TextDelta("\n"), TextDelta("\n"), TextDelta("Found it.")],
            "Found it.",
            [0],
            [0],
            "\n\nFound it.",
            id="split-lf-after-marker",
        ),
        pytest.param(
            [TextDelta("Checking.\r\n"), *_tool_pair("call-1", "read_file"), TextDelta("\r\nFound")],
            "Checking.\r\n\nFound",
            [1],
            [2],
            "Checking.\r\n\nFound",
            id="crlf-around-marker",
        ),
        pytest.param(
            [*_tool_pair("call-1", "read_file"), TextDelta("\r\n\r\nAfter.")],
            "After.",
            [0],
            [0],
            "\r\n\r\nAfter.",
            id="double-crlf-after-marker",
        ),
        pytest.param(
            [*_tool_pair("call-1", "read_file"), TextDelta("\r"), TextDelta("\nX")],
            "X",
            [0],
            [0],
            "\r\nX",
            id="split-cr-lf-after-marker",
        ),
        pytest.param(
            [*_tool_pair("call-1", "read_file"), TextDelta("\r\n"), TextDelta("After.")],
            "After.",
            [0],
            [0],
            "\r\nAfter.",
            id="newline-only-crlf-after-marker",
        ),
        pytest.param(
            [TextDelta("Checking.\r"), *_tool_pair("call-1", "read_file"), TextDelta("After.")],
            "Checking.\r\n\nAfter.",
            [1],
            [2],
            "Checking.\r\n\nAfter.",
            id="lone-cr-before-marker",
        ),
        pytest.param(
            [TextDelta("Doc\r\n\r\n"), *_tool_pair("call-1", "read_file")],
            "Doc\r\n\r",
            [1],
            [2],
            "Doc\r\n\r\n",
            id="crlf-blank-line-before-trailing-marker",
        ),
        pytest.param(
            [
                TextDelta("Doc\r\n\r\n"),
                ToolStarted(ToolExecution(tool_call_id="call-1", tool_name="read_file", tool_args={}).call),
            ],
            "Doc\r\n\r",
            [1],
            [2],
            "Doc\r\n\r\n",
            id="crlf-blank-line-before-pending-marker",
        ),
        pytest.param(
            [TextDelta("Before\r\n\r\n"), *_tool_pair("call-1", "read_file"), TextDelta("After")],
            "Before\r\n\r\n\nAfter",
            [1],
            [3],
            "Before\r\n\r\nAfter",
            id="crlf-blank-line-before-interior-marker",
        ),
        pytest.param(
            [TextDelta("Checking."), *_tool_pair("call-1", "read_file"), *_tool_pair("call-2", "shell")],
            "Checking.",
            [1, 1],
            [1, 1],
            "Checking.",
            id="trailing-completed-markers",
        ),
        pytest.param(
            [
                TextDelta("Checking."),
                ToolStarted(ToolExecution(tool_call_id="call-1", tool_name="read_file", tool_args={}).call),
            ],
            "Checking.",
            [1],
            [1],
            "Checking.",
            id="trailing-pending-marker",
        ),
    ],
)
async def test_tool_markers_strip_to_clean_wire_body_without_blank_lines(
    tmp_path: Path,
    chunks: list[object],
    expected_body: str,
    expected_at: list[int],
    expected_body_line: list[int],
    expected_hidden: str,
) -> None:
    """Streamed and collected replies send a clean v3 body that reads back exactly; hidden calls leave only text."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    paths = runtime_paths_for(config)
    mock_client = _sending_client_mock()

    async def stream() -> AsyncIterator[object]:
        for chunk in chunks:
            yield chunk

    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=paths,
        show_tool_calls=True,
        **reply_hooks(),
    )
    await _consume_streaming_chunks_for_test(mock_client, stream(), streaming)
    prepared = await streaming._prepare_delivery_async(is_final=True, allow_empty_progress=False)
    assert prepared is not None
    streamed_wire = tool_markers_out_of_text(prepared.content)
    assert streamed_wire["body"] == expected_body
    assert "🔧" not in streamed_wire["body"]
    assert streamed_wire["io.mindroom.tool_trace"]["version"] == 3
    assert [event["at"] for event in streamed_wire["io.mindroom.tool_trace"]["events"]] == expected_at
    assert [event["body_line"] for event in streamed_wire["io.mindroom.tool_trace"]["events"]] == expected_body_line
    assert tool_markers_in_text(streamed_wire) == prepared.content

    collected_body, collected_trace = await collect_streamed_response_content(
        stream(),
        presentation=CollectedStreamPresentation(show_tool_calls=True),
    )
    collected_content = format_message_with_mentions(
        config,
        paths,
        collected_body,
        extra_content=build_tool_trace_content(collected_trace),
    )
    collected_wire = tool_markers_out_of_text(collected_content)
    assert collected_wire["body"] == expected_body
    assert "🔧" not in collected_wire["body"]
    assert collected_wire["io.mindroom.tool_trace"]["version"] == 3
    assert [event["at"] for event in collected_wire["io.mindroom.tool_trace"]["events"]] == expected_at
    assert [event["body_line"] for event in collected_wire["io.mindroom.tool_trace"]["events"]] == expected_body_line
    assert tool_markers_in_text(collected_wire) == collected_content

    hidden = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=paths,
        show_tool_calls=False,
        **reply_hooks(),
    )
    await _consume_streaming_chunks_for_test(mock_client, stream(), hidden)
    assert hidden.has_progress() is True
    assert hidden.accumulated_text == expected_hidden


@pytest.mark.asyncio
async def test_prose_boundary_is_preserved_in_streamed_and_collected_replies(tmp_path: Path) -> None:
    """A model-request boundary starts one new paragraph even if its first delta is only newlines."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        **reply_hooks(),
    )
    chunks = (TextDelta("First."), TextDelta("\r\n", separate=True), TextDelta("Sec"), TextDelta("ond."))
    await _consume_streaming_chunks_for_test(_sending_client_mock(), _aiter(*chunks), streaming)
    collected, _ = await collect_streamed_response_content(
        _aiter(*chunks),
        presentation=CollectedStreamPresentation(show_tool_calls=False),
    )
    assert streaming.accumulated_text == collected == "First.\n\nSecond."


@pytest.mark.asyncio
async def test_tool_marker_edge_cases_hidden_progress_replacement_and_teams(tmp_path: Path) -> None:
    """Cover hidden leading progress, calls-only replies, replacement inline mentions, and teams."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    paths = runtime_paths_for(config)
    mock_client = _sending_client_mock()

    # 1. Leading hidden ToolStarted marks progress while accumulated_text stays empty.
    hidden = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=paths,
        show_tool_calls=False,
        **reply_hooks(),
    )
    await _consume_streaming_chunks_for_test(
        mock_client,
        _aiter(ToolStarted(ToolExecution(tool_call_id="call-h1", tool_name="shell", tool_args={}).call)),
        hidden,
    )
    assert hidden.accumulated_text == ""
    assert hidden.has_progress() is True

    # 2. Trailing markers only (no prose) stay v2 with canonical spacing and no leading/trailing blank lines.
    calls_only_body, calls_only_trace = await collect_streamed_response_content(
        _aiter(*_tool_pair("call-1", "read_file"), *_tool_pair("call-2", "shell")),
        presentation=CollectedStreamPresentation(show_tool_calls=True),
    )
    assert calls_only_body == "🔧 `read_file` [1]\n\n🔧 `shell` [2]"
    calls_only_content = format_message_with_mentions(
        config,
        paths,
        calls_only_body,
        extra_content=build_tool_trace_content(calls_only_trace),
    )
    assert tool_markers_out_of_text(calls_only_content) is calls_only_content

    # 3. Replacement-mode snapshot quoting a pending marker inline still appends and completes the real marker line.
    inline_sentence = "What does 🔧 `read` [1] ⏳ mean?"
    replacement = ReplacementStreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=paths,
        show_tool_calls=True,
        **reply_hooks(),
    )
    read_call = ToolExecution(tool_call_id="call-r1", tool_name="read", tool_args={}, result="ok").call
    await _consume_streaming_chunks_for_test(
        mock_client,
        _aiter(ToolStarted(read_call), StructuredStreamChunk(content=inline_sentence), ToolCompleted(read_call)),
        replacement,
    )
    assert replacement.accumulated_text == f"{inline_sentence}\n\n🔧 `read` [1]"
    prepared_rep = await replacement._prepare_delivery_async(is_final=True, allow_empty_progress=False)
    assert prepared_rep is not None
    rep_wire = tool_markers_out_of_text(prepared_rep.content)
    assert rep_wire["body"] == inline_sentence
    assert rep_wire["io.mindroom.tool_trace"]["version"] == 3
    assert tool_markers_in_text(rep_wire) == prepared_rep.content

    # 4. Team slots with consecutive leading and mid-paragraph calls strip cleanly to v3.
    team = TeamStreamPresentation.new(["alpha", "beta"], ["Alpha", "Beta"], show_tool_calls=True)
    for cid, name in (("t1", "read_file"), ("t2", "shell")):
        call = ToolExecution(tool_call_id=cid, tool_name=name, tool_args={}, result="ok").call
        team.start_tool(call, member_id="alpha")
        team.complete_tool(call, member_id="alpha")
    team.append_member("alpha", "Done.")
    team.append_member("beta", "Checking.")
    for cid, name in (("t3", "read_file"), ("t4", "shell")):
        call = ToolExecution(tool_call_id=cid, tool_name=name, tool_args={}, result="ok").call
        team.start_tool(call, member_id="beta")
        team.complete_tool(call, member_id="beta")
    team.append_member("beta", "Found it.")
    team.append_consensus("Agreed.")
    team_content = format_message_with_mentions(
        config,
        paths,
        team.render_body(finished=True),
        extra_content=build_tool_trace_content(team.tool_trace),
    )
    team_wire = tool_markers_out_of_text(team_content)
    assert team_wire["io.mindroom.tool_trace"]["version"] == 3
    assert "🔧" not in team_wire["body"]
    assert team_wire["body"] == (
        "🤝 **Team Response** (Alpha, Beta):\n\n"
        "**Alpha**:\n\nDone.\n\n"
        "**Beta**: Checking.\n\nFound it.\n\n"
        "\n**Team Consensus**:\n\nAgreed."
    )
    assert tool_markers_in_text(team_wire) == team_content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deltas",
    [
        ["🔧 `read` [1]", " is literal."],
        ["```\n🔧 `x` [1]", "\n```"],
        ["🔧 `x` [1]", "\n", "next"],
    ],
)
async def test_marker_shaped_prose_joins_as_plain_text_however_its_deltas_split(
    tmp_path: Path,
    deltas: list[str],
) -> None:
    """With no tool event between them, deltas that look like a marker join as they came, in every kind of reply."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **reply_hooks(),
    )
    await _consume_streaming_chunks_for_test(_sending_client_mock(), _aiter(*map(TextDelta, deltas)), streaming)
    collected, _ = await collect_streamed_response_content(
        _aiter(*map(TextDelta, deltas)),
        presentation=CollectedStreamPresentation(show_tool_calls=True),
    )
    team = TeamStreamPresentation.new(["alpha"], ["Alpha"], show_tool_calls=True)
    for delta in deltas:
        team.append_member_run("alpha", "run-1", delta)
        team.append_consensus(delta)

    assert streaming.accumulated_text == collected == team.per_member["alpha"] == team.consensus == "".join(deltas)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        pytest.param(
            "Example:\n\n```\n🔧 `read` [1] ⏳\n```",
            "Example:\n\n```\n🔧 `read` [1] ⏳\n```\n\n🔧 `read` [1]",
            id="fenced-quote",
        ),
        pytest.param(
            "Example:\r\n\r\n🔧 `read` [1] ⏳\r\n\r\nend",
            "Example:\r\n\r\n🔧 `read` [1] ⏳\r\n\r\nend\n\n🔧 `read` [1]",
            id="crlf-quote",
        ),
        pytest.param("🔧 `read` [1] ⏳\n\nDoc", "🔧 `read` [1]\n\nDoc", id="own-marker-first"),
        pytest.param("Doc\n\n🔧 `read` [1] ⏳", "Doc\n\n🔧 `read` [1]", id="own-marker-last"),
        # As a collected reply writes the marker of a call below text that ends in a CRLF blank line.
        pytest.param(
            "Doc\r\n\r\n\n🔧 `read` [1] ⏳\n\nAfter",
            "Doc\r\n\r\n\n🔧 `read` [1]\n\nAfter",
            id="own-marker-below-crlf-blank-line",
        ),
    ],
)
async def test_a_replacement_snapshot_holds_its_pending_call_as_one_marker_paragraph(
    tmp_path: Path,
    snapshot: str,
    expected: str,
) -> None:
    """A snapshot that only quotes its pending call's marker gets the call's own, which alone the completion marks."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    replacement = ReplacementStreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **reply_hooks(),
    )
    call = ToolExecution(tool_call_id="call-1", tool_name="read", tool_args={}, result="ok").call

    await _consume_streaming_chunks_for_test(
        _sending_client_mock(),
        _aiter(ToolStarted(call), StructuredStreamChunk(content=snapshot), ToolCompleted(call)),
        replacement,
    )

    assert replacement.accumulated_text == expected


def test_newlines_dropped_after_a_tool_call_do_not_count_as_received_text(tmp_path: Path) -> None:
    """Only appended characters count toward the next edit; an empty append still marks a presentation change."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **reply_hooks(),
    )
    streaming._append_incremental_text("Checking.")
    streaming._append_tool_marker("🔧 `read` [1] ⏳")
    counted, delta_at = streaming.chars_since_last_update, streaming.last_delta_at
    assert counted == len("Checking.\n\n🔧 `read` [1] ⏳")

    streaming._append_incremental_text("\r\n")
    assert (streaming.chars_since_last_update, streaming.last_delta_at) == (counted, delta_at)

    streaming.last_delta_at = None
    streaming._append_incremental_text("")
    assert streaming.chars_since_last_update == counted
    assert streaming.last_delta_at is not None

    streaming._append_incremental_text("\nDone")
    assert streaming.accumulated_text == "Checking.\n\n🔧 `read` [1] ⏳\n\nDone"
    assert streaming.chars_since_last_update == len(streaming.accumulated_text)


@pytest.mark.asyncio
async def test_streaming_tool_calls_only_progress_edit_sends_thinking_placeholder_without_markers(
    tmp_path: Path,
) -> None:
    """A real streaming tool-calls-only progress edit sends Thinking... with placeholder_body=True and zero markers."""
    config = bind_runtime_paths(Config(), test_runtime_paths(tmp_path))
    paths = runtime_paths_for(config)
    mock_client = _sending_client_mock()
    mock_client.user_id = "@mindroom_code:localhost"

    pending_call = ToolExecution(tool_call_id="call-2", tool_name="shell", tool_args={"cmd": "pwd"}).call
    streaming = StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve("!room:localhost", None, "$src"),
        config=config,
        runtime_paths=paths,
        show_tool_calls=True,
        **reply_hooks(),
    )
    await _consume_streaming_chunks_for_test(
        mock_client,
        _aiter(*_tool_pair("call-1", "read_file"), ToolStarted(pending_call)),
        streaming,
    )
    prepared = await streaming._prepare_delivery_async(is_final=False, allow_empty_progress=False)
    assert prepared is not None
    assert prepared.content["body"] == "🔧 `read_file` [1]\n\n🔧 `shell` [2] ⏳"

    mock_client.room_send = AsyncMock(return_value=nio.RoomSendResponse("$edit", "!room:localhost"))
    delivered = await edit_message_result(
        mock_client,
        "!room:localhost",
        "$reply",
        prepared.content,
        prepared.display_text,
        provenance=SYSTEM_OUTPUT,
    )
    assert delivered is not None
    wire = mock_client.room_send.await_args.kwargs["content"]
    assert wire["body"] == "* Thinking..."
    assert wire["formatted_body"] == "<p>Thinking...</p>\n"
    assert wire["m.new_content"]["body"] == "Thinking..."
    assert wire["m.new_content"]["formatted_body"] == "<p>Thinking...</p>\n"
    assert wire["m.new_content"]["io.mindroom.tool_trace"]["version"] == 3
    assert wire["m.new_content"]["io.mindroom.tool_trace"]["placeholder_body"] is True
    assert "🔧" not in wire["body"]
    assert "🔧" not in wire["formatted_body"]
    assert "🔧" not in wire["m.new_content"]["body"]
    assert "🔧" not in wire["m.new_content"]["formatted_body"]
    assert tool_markers_in_text(wire) == build_edit_event_content(
        event_id="$reply",
        new_content=prepared.content,
        new_text=prepared.display_text,
    )
