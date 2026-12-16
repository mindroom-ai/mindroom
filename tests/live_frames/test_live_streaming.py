"""A streamed reply's live frames and the durable checkpoints they make of its edits."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import nio
import pytest

import mindroom.live_frames.frames as frames_module
import mindroom.live_frames.publisher as publisher_module
import mindroom.streaming as streaming_module
import mindroom.tool_system.events as events_module
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig, RouterConfig, StreamingConfig
from mindroom.final_delivery import Cancelled
from mindroom.history.reply_compactions import ReplyCompactions
from mindroom.history.types import CompactionLifecycleStart
from mindroom.live_frames.frames import LIVE_CHECKPOINT_KEY, LIVE_EVENT_TYPE, LiveDocs, fitted_tools
from mindroom.live_frames.publisher import LivePublisher
from mindroom.live_frames.transport import LiveSendOutcome, frame_fits, send_live_frame
from mindroom.llm.events import ReportedCall, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.provider import ReasoningDelta, TextDelta
from mindroom.llm.provider import TextDelta as ProviderTextDelta
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.mentions import visible_markdown
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_KEY,
    STREAM_STATUS_STREAMING,
)
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import PROGRESS_PLACEHOLDER, Presentation, Segment, after_restart, render_body
from mindroom.reply_scope import current_span
from mindroom.response_sources import Owned
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.streaming import (
    StreamCompletion,
    _StreamingResponse,
    send_streaming_response,
    stream_progress_edits,
)
from mindroom.tool_system.events import (
    StreamingLifecycleSuspensionError,
    StructuredStreamChunk,
    ToolTraceEntry,
    serialize_tool_trace_entry,
)
from mindroom.tool_system.runtime_context import WorkerProgressEvent, get_worker_progress_pump
from mindroom.workers.models import WorkerReadyProgress
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.streaming_helpers import FakeReplyRecords
from tests.test_reply_endings_characterization import (  # noqa: F401 - echo_tool is a pytest fixture
    _ECHO_TOOL,
    _auditable_schedule,
    _explode,
    _respond_auto_approved,
    _trace_events,
    _turn,
    echo_tool,
)
from tests.test_streaming_finalize import _delivery_gateway, _reply_span, _stream_request

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore

_ROOM_ID = "!room:localhost"


def _config(tmp_path: Path, **streaming: Any) -> Config:  # noqa: ANN401
    config = Config(
        agents={"code": AgentConfig(display_name="Code", rooms=[_ROOM_ID])},
        models={"default": ModelConfig(provider="ollama", id="test-model")},
        router=RouterConfig(model="default"),
        defaults=DefaultsConfig(streaming=StreamingConfig(**streaming)),
    )
    return bind_runtime_paths(config, test_runtime_paths(tmp_path))


class _Frames:
    """The frames a reply sent, answered by a scripted outcome per frame."""

    def __init__(self, outcomes: list[LiveSendOutcome] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.outcomes = outcomes or []

    async def send(
        self,
        _client: nio.AsyncClient,
        room_id: str,
        frame: dict[str, Any],
        *,
        transaction_id: str,
        withhold: Callable[[], bool] | None,
    ) -> LiveSendOutcome:
        assert room_id == _ROOM_ID
        assert transaction_id == f"{frame['sid']}.{frame['seq']}"
        assert withhold is None
        self.sent.append(frame)
        return self.outcomes.pop(0) if self.outcomes else LiveSendOutcome.SENT


@pytest.fixture
def frames(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Frames]:
    """Relay live frames through a recording sender, ticking every 10 ms."""
    recorder = _Frames()

    async def relays(_homeserver_url: str) -> bool:
        return True

    monkeypatch.setattr(streaming_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(publisher_module, "send_live_frame", recorder.send)
    monkeypatch.setattr(publisher_module, "_FRAME_INTERVAL_SECONDS", 0.01)
    return recorder


class _Edits:
    """Progress edits the stream sent to Matrix."""

    def __init__(self) -> None:
        self.contents: list[dict[str, Any]] = []

    async def edit(
        self,
        _client: object,
        _room_id: str,
        _event_id: str,
        content: dict[str, Any],
        _text: str,
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        self.contents.append(content)
        return DeliveredMatrixEvent(event_id=f"$edit{len(self.contents)}", content_sent=dict(content))


async def _deliver(content: dict[str, Any]) -> DeliveredMatrixEvent:
    return DeliveredMatrixEvent(event_id="$answer", content_sent=dict(content))


def _records() -> FakeReplyRecords:
    async def send(_client: object, _room_id: str, content: dict[str, Any]) -> DeliveredMatrixEvent:
        return await _deliver(content)

    return FakeReplyRecords(send=send)


async def _stream(
    *chunks: str | float | ReasoningDelta | ToolStarted | ToolProgress | ToolCompleted | Callable[[], object],
) -> AsyncIterator[Any]:
    """Yield text, reasoning, and tool events, pausing for each float and calling each callable as the turn would."""
    for chunk in chunks:
        if isinstance(chunk, float):
            await asyncio.sleep(chunk)
        elif isinstance(chunk, str):
            yield TextDelta(chunk)
        elif isinstance(chunk, ReasoningDelta | ToolStarted | ToolProgress | ToolCompleted):
            yield chunk
        else:
            chunk()


async def _run(
    config: Config,
    stream: AsyncIterator[Any],
    records: FakeReplyRecords,
    edits: _Edits,
    *,
    placeholder_event_id: str | None = None,
    existing_answer_event_id: str | None = None,
    show_tool_calls: bool = True,
    compactions: ReplyCompactions | None = None,
    base_presentation: Presentation | None = None,
    placeholder_ready: Callable[[], Awaitable[bool]] | None = None,
    hold_no_reply: bool = False,
    client: nio.AsyncClient | None = None,
    withhold_draft: Callable[[], bool] | None = None,
) -> StreamCompletion:
    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=edits.edit)):
        return await send_streaming_response(
            client or make_matrix_client_mock(user_id="@mindroom_code:localhost"),
            MessageTarget.resolve(_ROOM_ID, None, "$question"),
            config,
            runtime_paths_for(config),
            stream,
            provenance=UNRESTRICTED_OUTPUT,
            existing_event_id=placeholder_event_id or existing_answer_event_id,
            adopt_existing_placeholder=placeholder_event_id is not None,
            show_tool_calls=show_tool_calls,
            compactions=compactions,
            base_presentation=base_presentation,
            placeholder_ready=placeholder_ready,
            hold_no_reply=hold_no_reply,
            withhold_draft=withhold_draft,
            **records.hooks(),
        )


@pytest.mark.asyncio
async def test_frames_carry_progress_and_durable_edits_wait_for_the_checkpoint(tmp_path: Path, frames: _Frames) -> None:
    """Text after the first message goes out as frames, and the terminal edit names the last frame it covers."""
    records, edits = _records(), _Edits()
    # Without frames, this ramp would edit the message after every chunk.
    config = _config(tmp_path, min_update_interval=0.01, interval_ramp_seconds=60)
    completion = await _run(config, _stream("Hello", 0.05, " world", 0.05, "!", 0.05), records, edits)

    assert edits.contents == []
    assert frames.sent[0]["seq"] == 0
    assert frames.sent[0]["reply"] == "$answer"
    assert frames.sent[0]["snapshot"]["status"] == "streaming"
    assert [frame["seq"] for frame in frames.sent] == list(range(len(frames.sent)))
    assert all("delta" in frame for frame in frames.sent[1:])
    final_md = frames.sent[0]["snapshot"]["md"]
    for frame in frames.sent[1:]:
        splice = frame["delta"]["md"]
        final_md = final_md[: splice["at"]] + splice["ins"] + final_md[splice["at"] + splice["del"] :]
    assert final_md == "Hello world!"
    assert completion.span.text == "Hello world!"
    assert completion.live_checkpoint == {"sid": frames.sent[-1]["sid"], "seq": frames.sent[-1]["seq"]}


@pytest.mark.asyncio
async def test_reasoning_streams_live_and_the_final_event_keeps_it(tmp_path: Path, frames: _Frames) -> None:
    """Reasoning never enters the answer text; frames show it, and the terminal update keeps it with its duration."""
    records, edits = _records(), _Edits()
    stream = _stream("Answer", 0.03, ReasoningDelta("Checking the cache"), 0.05, " is ready.", 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits)

    assert completion.span.text == "Answer is ready."
    assert (completion.reasoning_content or {})["text"] == "Checking the cache"
    assert (completion.reasoning_content or {})["duration_ms"] >= 40
    shown = [
        frame.get("snapshot", {}).get("reasoning") or frame.get("delta", {}).get("reasoning") for frame in frames.sent
    ]
    assert any(shown)
    assert all("io.mindroom.reasoning" not in content for content in edits.contents)
    assert all("io.mindroom.reasoning" not in (write.content or {}) for write in records.writes)


def _reasoning_segment_stream() -> AsyncIterator[Any]:
    started = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"})
    completed = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"}, result="ok")
    return _stream(
        ReasoningDelta("🙂 first"),
        0.05,
        ToolStarted(started),
        0.05,
        ToolCompleted(completed),
        0.05,
        ReasoningDelta("second"),
        0.05,
        "Done.",
        0.05,
    )


def _live_list(sent: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """The list under ``key`` the frames left, taking each snapshot's and each delta that carries one."""
    current: list[dict[str, Any]] = []
    for frame in sent:
        current = frame.get("snapshot", frame.get("delta", {})).get(key, current)
    return current


@pytest.mark.asyncio
async def test_reasoning_segments_record_where_each_began(tmp_path: Path, frames: _Frames) -> None:
    """Each reasoning segment keeps its UTF-16 start, the tool calls before it, and its own duration."""
    records, edits = _records(), _Edits()
    completion = await _run(
        _config(tmp_path),
        _reasoning_segment_stream(),
        records,
        edits,
        placeholder_event_id="$placeholder",
    )

    reasoning = completion.reasoning_content or {}
    assert reasoning["text"] == "🙂 first\n\nsecond"
    segments = reasoning["segments"]
    assert [(segment["start"], segment["after_tool"]) for segment in segments] == [
        (0, 0),
        (len("🙂 first\n\n".encode("utf-16-le")) // 2, 1),
    ]
    assert segments[1]["start"] == 10
    assert all(isinstance(segment["duration_ms"], int) and segment["duration_ms"] >= 0 for segment in segments)
    assert abs(sum(segment["duration_ms"] for segment in segments) - reasoning["duration_ms"]) <= len(segments)
    assert _live_list(frames.sent, "segments") == [
        {"start": segment["start"], "after_tool": segment["after_tool"]} for segment in segments
    ]


@pytest.mark.asyncio
async def test_reasoning_segments_anchor_to_the_top_when_tool_calls_are_hidden(tmp_path: Path, frames: _Frames) -> None:
    """Without tool-call markers in the body, every segment sits at the top of the reply."""
    records, edits = _records(), _Edits()
    completion = await _run(
        _config(tmp_path),
        _reasoning_segment_stream(),
        records,
        edits,
        placeholder_event_id="$placeholder",
        show_tool_calls=False,
    )

    segments = (completion.reasoning_content or {})["segments"]
    assert len(segments) == 2
    assert all(segment["after_tool"] == 0 for segment in segments)
    assert all(segment["after_tool"] == 0 for segment in _live_list(frames.sent, "segments"))


@pytest.mark.asyncio
async def test_empty_reasoning_deltas_open_no_segment(tmp_path: Path, frames: _Frames) -> None:
    """A provider's empty reasoning delta adds no segment, so segment starts stay strictly increasing."""
    records, edits = _records(), _Edits()
    started = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"})
    completed = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"}, result="ok")
    stream = _stream(
        ReasoningDelta(""),
        0.03,
        ToolStarted(started),
        0.03,
        ToolCompleted(completed),
        0.03,
        ReasoningDelta("a"),
        0.03,
        "Answer",
        0.03,
        ReasoningDelta(""),
        0.03,
        " is",
        0.03,
        ReasoningDelta("b"),
        0.03,
        " ready.",
        0.03,
    )
    completion = await _run(_config(tmp_path), stream, records, edits, placeholder_event_id="$placeholder")

    reasoning = completion.reasoning_content or {}
    assert reasoning["text"] == "a\n\nb"
    assert [(segment["start"], segment["after_tool"]) for segment in reasoning["segments"]] == [(0, 1), (3, 1)]
    assert _live_list(frames.sent, "segments") == [{"start": 0, "after_tool": 1}, {"start": 3, "after_tool": 1}]


@pytest.mark.asyncio
async def test_reasoning_after_two_tool_calls_anchors_after_the_second(tmp_path: Path, frames: _Frames) -> None:
    """A segment that begins after two completed tool calls counts both of them."""
    records, edits = _records(), _Edits()
    first = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"})
    second = ReportedCall(tool_call_id="call-2", tool_name="web_search", tool_args={"query": "nio"})
    stream = _stream(
        ToolStarted(first),
        0.03,
        ToolCompleted(
            ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"}, result="ok"),
        ),
        0.03,
        ToolStarted(second),
        0.03,
        ToolCompleted(
            ReportedCall(tool_call_id="call-2", tool_name="web_search", tool_args={"query": "nio"}, result="ok"),
        ),
        0.03,
        ReasoningDelta("Both searches agree."),
        0.03,
        "Answer.",
        0.03,
    )
    completion = await _run(_config(tmp_path), stream, records, edits, placeholder_event_id="$placeholder")

    (segment,) = (completion.reasoning_content or {})["segments"]
    assert (segment["start"], segment["after_tool"]) == (0, 2)
    assert _live_list(frames.sent, "segments") == [{"start": 0, "after_tool": 2}]


@pytest.mark.asyncio
async def test_a_reasoning_segment_open_at_the_end_gets_its_duration(tmp_path: Path, frames: _Frames) -> None:
    """A stream that ends while reasoning closes that segment before the terminal update records it."""
    records, edits = _records(), _Edits()
    stream = _stream("Answer", 0.03, ReasoningDelta("Still thinking"), 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits)

    assert frames.sent
    (segment,) = (completion.reasoning_content or {})["segments"]
    assert isinstance(segment["duration_ms"], int)
    assert segment["duration_ms"] >= 40


@pytest.mark.asyncio
async def test_reasoning_time_starts_when_the_provider_says_reasoning_began(tmp_path: Path, frames: _Frames) -> None:
    """A provider that sends reasoning only after the model finished it says when it began, and the duration counts it."""
    records, edits = _records(), _Edits()
    began = time.monotonic() - 3.0
    completion = await _run(
        _config(tmp_path),
        _stream(ReasoningDelta("Planned", started_at=began), 0.02, "Done.", 0.02),
        records,
        edits,
    )

    assert frames.sent
    assert (completion.reasoning_content or {})["duration_ms"] >= 3000


class _Compaction:
    """One automatic compaction the turn runs while its reply streams, recorded through the reply's recorder."""

    def __init__(self, recorder: ReplyCompactions) -> None:
        self.recorder = recorder
        self.entry_id: str | None = None

    def start(self) -> None:
        self.entry_id = self.recorder.start(
            CompactionLifecycleStart(
                mode="auto",
                session_id="session-1",
                scope="agent:code",
                summary_model="haiku",
                before_tokens=30_000,
                history_budget_tokens=100_000,
                runs_before=20,
            ),
        )

    def progress(self) -> None:
        assert self.entry_id is not None
        self.recorder.update(self.entry_id, status="running", after_tokens=9_000, runs_remaining=12, duration_ms=50)

    def succeed(self) -> None:
        assert self.entry_id is not None
        self.recorder.update(self.entry_id, status="success", after_tokens=4_000, compacted_run_count=20)

    def fail(self) -> None:
        assert self.entry_id is not None
        self.recorder.update(self.entry_id, status="failed", failure_reason="Summary model failed.", duration_ms=70)


@pytest.mark.asyncio
@pytest.mark.parametrize(("show_tool_calls", "after_tool"), [(True, 2), (False, 0)])
async def test_compaction_after_two_tool_calls_anchors_after_the_shown_ones(
    tmp_path: Path,
    frames: _Frames,
    show_tool_calls: bool,
    after_tool: int,
) -> None:
    """A compaction after two tool calls sits after the second when they show, else at the top of the reply."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    first = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"})
    second = ReportedCall(tool_call_id="call-2", tool_name="web_search", tool_args={"query": "nio"})
    stream = _stream(
        ToolStarted(first),
        0.03,
        ToolCompleted(ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={}, result="ok")),
        0.03,
        ToolStarted(second),
        0.03,
        ToolCompleted(ReportedCall(tool_call_id="call-2", tool_name="web_search", tool_args={}, result="ok")),
        0.03,
        compaction.start,
        0.05,
        compaction.succeed,
        0.05,
        "Answer.",
        0.03,
    )
    await _run(
        _config(tmp_path),
        stream,
        records,
        edits,
        placeholder_event_id="$placeholder",
        show_tool_calls=show_tool_calls,
        compactions=recorder,
    )

    compactions = recorder.content()
    assert compactions is not None
    [entry] = compactions
    [live_entry] = _live_list(frames.sent, "compactions")
    assert live_entry["status"] == "success"
    assert entry["after_tool"] == live_entry["after_tool"] == after_tool


@pytest.mark.asyncio
@pytest.mark.parametrize(("show_tool_calls", "after_tool"), [(True, 1), (False, 0)])
async def test_compaction_in_a_resumed_reply_anchors_after_the_resumed_tools(
    tmp_path: Path,
    frames: _Frames,
    show_tool_calls: bool,
    after_tool: int,
) -> None:
    """Earlier visible calls count in the replay's frame and terminal reasoning anchors, as well as its compactions."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    base_presentation = after_restart(
        Presentation(
            segments=(
                Segment(
                    kind="answer",
                    text="🔧 `counter` [1]\n\nHalf of the report",
                    tool_trace=(
                        ToolTraceEntry("tool_call_completed", "counter", args_preview="{}", result_preview="1"),
                    ),
                ),
            ),
        ),
    )
    stream = _stream(
        compaction.start,
        0.05,
        compaction.succeed,
        0.05,
        ReasoningDelta("Continue the report."),
        "Hello @alice:matrix.org ",
        0.05,
    )
    completion = await _run(
        _config(tmp_path),
        stream,
        records,
        edits,
        placeholder_event_id="$placeholder",
        show_tool_calls=show_tool_calls,
        compactions=recorder,
        base_presentation=base_presentation,
    )

    compactions = recorder.content()
    assert compactions is not None
    [entry] = compactions
    [reasoning] = (completion.reasoning_content or {})["segments"]
    assert reasoning["after_tool"] == after_tool
    assert _live_list(frames.sent, "segments") == [{"start": 0, "after_tool": after_tool}]
    # The raw span's trailing space makes this a complete mention, even though segment rendering trims it.
    assert _shown_by(frames, "@alice:matrix.org")()
    assert _shown_by(frames, "Half of the report")()
    assert entry["after_tool"] == after_tool
    assert [live["after_tool"] for live in _live_list(frames.sent, "compactions")] == [after_tool]
    # The stopped attempt already showed part of the reply, so the compaction sits inside it.
    assert entry["phase"] == "mid_turn"


def _hidden_tool_call() -> tuple[ToolStarted | ToolCompleted | float, ...]:
    call = ReportedCall(tool_call_id="call-1", tool_name="switch_thread_model", tool_args={})
    done = ReportedCall(tool_call_id="call-1", tool_name="switch_thread_model", tool_args={}, result="ok")
    return (ToolStarted(call), 0.03, ToolCompleted(done), 0.03)


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
@pytest.mark.parametrize(
    ("before", "phase"),
    [
        pytest.param((), "pre_turn", id="nothing-yet"),
        pytest.param(("Partial", 0.05), "mid_turn", id="after-text"),
        # A model switch prepares its second attempt's history after the first attempt's hidden tool call.
        pytest.param(_hidden_tool_call(), "mid_turn", id="after-a-hidden-tool-call"),
    ],
)
async def test_a_compaction_is_mid_turn_once_the_reply_produced_something(
    tmp_path: Path,
    before: tuple[Any, ...],
    phase: str,
) -> None:
    """The reply decides the phase: before it produced anything the compaction ran before replying, else inside it."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    stream = _stream(*before, compaction.start, 0.05, compaction.succeed, 0.05, "Answer.", 0.03)
    await _run(
        _config(tmp_path),
        stream,
        records,
        edits,
        placeholder_event_id="$placeholder",
        show_tool_calls=False,
        compactions=recorder,
    )

    compactions = recorder.content()
    assert compactions is not None
    [entry] = compactions
    assert entry["phase"] == phase
    assert entry["after_tool"] == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
@pytest.mark.parametrize("approved", [False, True], ids=["declined", "approved"])
async def test_compaction_before_the_participation_decision_creates_no_reply(tmp_path: Path, approved: bool) -> None:
    """A compaction before the turn may become visible sends nothing: a declined turn leaves no reply.

    An approved one's placeholder, sent once the decision allows it, carries the entry.
    """
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    decided = asyncio.Event()
    creates_before_decision: list[int] = []

    async def placeholder_ready() -> bool:
        await decided.wait()
        return approved

    def decide() -> None:
        creates_before_decision.append(sum(write.kind == "create" for write in records.writes))
        decided.set()

    stream = _stream(compaction.start, 0.1, compaction.succeed, 0.1, decide, 0.05)
    await _run(
        _config(tmp_path, update_interval=0.05),
        stream,
        records,
        edits,
        compactions=recorder,
        placeholder_ready=placeholder_ready,
    )

    assert creates_before_decision == [0]
    creates = [write for write in records.writes if write.kind == "create"]
    if not approved:
        assert creates == []
        assert edits.contents == []
        return
    [create] = creates
    assert create.content is not None
    assert create.content["body"] == PROGRESS_PLACEHOLDER
    assert [entry["status"] for entry in create.content[COMPACTIONS_CONTENT_KEY]] == ["success"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
@pytest.mark.parametrize("live_frames", [False, True], ids=["edits", "frames"])
async def test_a_regenerations_compaction_never_blanks_the_answer_it_replaces(
    tmp_path: Path,
    live_frames: bool,
    frames: _Frames,
) -> None:
    """A compaction before a regeneration's first text leaves the prior answer; its first real write carries it."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    stream = _stream(compaction.start, 0.15, compaction.succeed, 0.15, "New answer.", 0.03)
    await _run(
        _config(tmp_path, update_interval=0.05, live_frames=live_frames),
        stream,
        records,
        edits,
        existing_answer_event_id="$prior_answer",
        compactions=recorder,
    )

    assert PROGRESS_PLACEHOLDER not in [content["body"] for content in edits.contents]
    shown = [content for content in edits.contents if COMPACTIONS_CONTENT_KEY in content]
    assert shown
    assert all(content["body"] == "New answer." for content in shown)
    if live_frames:
        # No frame goes out before the first text, and every later one only grows from it.
        assert frames.sent[0]["snapshot"]["md"] == "New answer."
        assert [live["status"] for live in _live_list(frames.sent, "compactions")] == ["success"]
    else:
        assert not frames.sent
    compactions = recorder.content()
    assert compactions is not None
    [entry] = compactions
    assert entry["status"] == "success"


@pytest.mark.asyncio
async def test_without_frames_a_compaction_rides_on_the_next_durable_write(tmp_path: Path) -> None:
    """A compaction alone never edits the placeholder; the next write the text makes carries its entry."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    stream = _stream(compaction.start, 0.2, "Partial", 0.2, compaction.succeed, 0.2, " answer.", 0.03)
    await _run(
        _config(tmp_path, update_interval=0.05, live_frames=False),
        stream,
        records,
        edits,
        placeholder_event_id="$placeholder",
        compactions=recorder,
    )

    assert edits.contents
    assert PROGRESS_PLACEHOLDER not in [content["body"] for content in edits.contents]
    assert [entry["status"] for entry in edits.contents[0][COMPACTIONS_CONTENT_KEY]] == ["running"]
    assert edits.contents[0]["body"] == "Partial"
    assert [entry["status"] for entry in (recorder.content() or [])] == ["success"]


@pytest.mark.asyncio
async def test_with_frames_a_compaction_shows_live_without_a_durable_write(tmp_path: Path, frames: _Frames) -> None:
    """Frames show a running compaction at once; no durable edit is made for it alone."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    stream = _stream(0.15, compaction.start, 0.4, "Done.", 0.03)
    await _run(
        _config(tmp_path, update_interval=0.1),
        stream,
        records,
        edits,
        placeholder_event_id="$placeholder",
        compactions=recorder,
    )

    assert [entry["status"] for entry in _live_list(frames.sent, "compactions")] == ["running"]
    assert PROGRESS_PLACEHOLDER not in [content["body"] for content in edits.contents]


def test_a_compaction_change_is_never_uncommitted_presentation(tmp_path: Path) -> None:
    """Compaction entries ride on durable writes; a change alone owes none, so no pause or checkpoint waits on it."""
    recorder = ReplyCompactions()
    config = _config(tmp_path)
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(_ROOM_ID, None, "$question"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        compactions=recorder,
        **_records().hooks(),
    )
    _Compaction(recorder).start()

    assert not streaming.has_uncommitted_presentation()


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
async def test_an_approval_pause_with_a_finished_compaction_pending_survives_refused_edits(tmp_path: Path) -> None:
    """A pause whose only unsent change is a finished compaction needs no edit, so Matrix refusing edits cannot fail it."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    suspension = StreamingLifecycleSuspensionError("paused")
    first_edit_landed = asyncio.Event()
    record_edit = edits.edit

    async def refuse_after_the_first(*args: Any, **kwargs: Any) -> DeliveredMatrixEvent | None:  # noqa: ANN401
        if first_edit_landed.is_set():
            return None
        delivered = await record_edit(*args, **kwargs)
        first_edit_landed.set()
        return delivered

    async def paused_stream() -> AsyncIterator[Any]:
        yield TextDelta("I checked the input.")
        await first_edit_landed.wait()
        compaction.start()
        compaction.succeed()
        await asyncio.sleep(0.1)
        raise suspension

    with patch.object(edits, "edit", new=refuse_after_the_first), pytest.raises(StreamingLifecycleSuspensionError):
        await _run(
            _config(tmp_path, update_interval=0.05, live_frames=False),
            paused_stream(),
            records,
            edits,
            placeholder_event_id="$placeholder",
            compactions=recorder,
        )

    assert [content["body"] for content in edits.contents] == ["I checked the input."]


@pytest.mark.asyncio
async def test_final_event_keeps_settled_compaction_and_reasoning(
    tmp_path: Path,
    journal_store: EventJournalStore,
    frames: _Frames,
) -> None:
    """The gateway freezes the settled metadata and the drained frame watermark in FINAL."""
    records, edits = _records(), _Edits()
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    send = AsyncMock(return_value=DeliveredMatrixEvent("$edit", {}))
    with patch("mindroom.delivery_gateway.send_frozen_outcome", send):
        async with _reply_span(principal, placeholder_event_id="$placeholder") as handle:
            compaction = _Compaction(handle.compactions)
            stream = _stream(
                compaction.start,
                0.03,
                compaction.progress,
                0.03,
                compaction.succeed,
                ReasoningDelta("Planned"),
                0.03,
                "Answer.",
                0.03,
            )
            completion = await _run(
                _config(tmp_path),
                stream,
                records,
                edits,
                placeholder_event_id="$placeholder",
                compactions=handle.compactions,
            )
            await gateway.deliver_final(_stream_request(completion))

    final = send.await_args.args[2]["m.new_content"]
    [entry] = final[COMPACTIONS_CONTENT_KEY]
    assert entry["status"] == "success"
    assert entry["after_tokens"] == 4_000
    assert entry["compacted_run_count"] == 20
    assert "runs_remaining" not in entry
    assert final["body"] == "Answer."
    assert final["io.mindroom.reasoning"]["text"] == "Planned"
    assert final[LIVE_CHECKPOINT_KEY] == {"sid": frames.sent[-1]["sid"], "seq": frames.sent[-1]["seq"]}


@pytest.mark.asyncio
async def test_failed_compaction_is_terminal_on_final_event(tmp_path: Path, frames: _Frames) -> None:
    """A compaction that failed mid-reply ends failed on the final event, with its reason."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    compaction = _Compaction(recorder)
    stream = _stream("Partial", 0.03, compaction.start, 0.03, compaction.progress, compaction.fail, " answer.", 0.03)
    await _run(_config(tmp_path), stream, records, edits, compactions=recorder)

    compactions = recorder.content()
    assert compactions is not None
    [entry] = compactions
    assert entry["status"] == "failed"
    assert entry["failure_reason"] == "Summary model failed."
    assert "runs_remaining" not in entry
    assert [live["status"] for live in _live_list(frames.sent, "compactions")] == ["failed"]


@pytest.mark.asyncio
async def test_reply_without_compactions_carries_no_key(tmp_path: Path, frames: _Frames) -> None:
    """A reply that ran no compaction writes no compactions key, durably or live."""
    records, edits, recorder = _records(), _Edits(), ReplyCompactions()
    await _run(_config(tmp_path), _stream("Hello", 0.05), records, edits, compactions=recorder)

    assert recorder.content() is None
    assert _live_list(frames.sent, "compactions") == []


@pytest.mark.asyncio
async def test_without_relaying_homeserver_edits_keep_their_ordinary_cadence(tmp_path: Path) -> None:
    """A homeserver that does not relay frames gets the usual fast progress edits and no watermark."""
    records, edits = _records(), _Edits()
    config = _config(tmp_path, update_interval=0.01, min_update_interval=0.01, interval_ramp_seconds=0)

    async def stream() -> AsyncIterator[TextDelta]:
        yield TextDelta("Hello")
        await asyncio.wait_for(_until(lambda: any(write.kind == "create" for write in records.writes)), timeout=5)
        await asyncio.sleep(0.03)  # Clear the 10 ms edit throttle after the create.
        yield TextDelta(" world")
        await asyncio.wait_for(_until(lambda: bool(edits.contents)), timeout=5)

    completion = await _run(config, stream(), records, edits)

    assert edits.contents
    assert completion.live_checkpoint is None


@pytest.mark.asyncio
async def test_switched_off_frames_are_never_sent(tmp_path: Path, frames: _Frames) -> None:
    """``defaults.streaming.live_frames: false`` keeps every reply on durable edits."""
    records, edits = _records(), _Edits()
    stream = _stream("Hello", 0.05, " world", 0.05)
    completion = await _run(_config(tmp_path, live_frames=False), stream, records, edits)

    assert frames.sent == []
    assert completion.live_checkpoint is None


@pytest.mark.asyncio
async def test_a_quiet_stream_still_gets_a_durable_checkpoint(tmp_path: Path, frames: _Frames) -> None:
    """While nothing arrives, as during a long tool call, the durable reply still catches up every update interval."""
    records, edits = _records(), _Edits()
    await _run(_config(tmp_path, update_interval=0.1), _stream("Hello", 0.05, " world", 0.4), records, edits)

    assert any(content["body"] == "Hello world" for content in edits.contents)
    checkpointed = [content["io.mindroom.live_checkpoint"] for content in edits.contents]
    assert all(checkpoint["sid"] == frames.sent[0]["sid"] for checkpoint in checkpointed)


@pytest.mark.asyncio
async def test_tool_calls_ride_in_frames_until_the_checkpoint(tmp_path: Path, frames: _Frames) -> None:
    """A tool start, which edits at once without frames, shows in frames and waits for the checkpoint."""
    records, edits = _records(), _Edits()
    started = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"})
    completed = ReportedCall(tool_call_id="call-1", tool_name="web_search", tool_args={"query": "matrix"}, result="ok")
    stream = _stream("Looking", 0.05, ToolStarted(started), 0.05, ToolCompleted(completed), 0.05, " done", 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits)

    assert edits.contents == []
    tools = [frame["delta"]["tools"] for frame in frames.sent if "tools" in frame.get("delta", {})]
    assert [change["set"][0][1]["type"] for change in tools] == ["tool_call_started", "tool_call_completed"]
    assert completion.span.tool_trace[0].type == "tool_call_completed"


@pytest.mark.asyncio
async def test_no_reply_prefix_stays_out_of_frames_and_checkpoints(tmp_path: Path, frames: _Frames) -> None:
    """Live and durable progress keep tool events but not the split no-report token."""
    records, edits = _records(), _Edits()
    call = ReportedCall(tool_call_id="call-1", tool_name="calculator", tool_args={})
    completion = await _run(
        _config(tmp_path, update_interval=0.05),
        _stream(ToolStarted(call), "no_", 0.10, "REpLy", 0.10, ToolCompleted(call), 0.10),
        records,
        edits,
        placeholder_event_id="$answer",
        hold_no_reply=True,
    )
    assert "no_reply" in completion.span.text.casefold()
    assert any("tools" in frame.get("delta", {}) for frame in frames.sent)
    assert all("no_" not in str(frame).casefold() for frame in frames.sent)
    assert edits.contents
    assert all("no_" not in content["body"].casefold() for content in edits.contents)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("automation", "partial", "held"),
    [
        pytest.param(True, "no_", True, id="prefix"),
        pytest.param(True, "NO_REPLY", True, id="marker"),
        pytest.param(True, "Partial finding.", False, id="finding"),
        pytest.param(False, "NO_REPLY", False, id="ordinary-reply"),
    ],
)
async def test_provider_failure_keeps_the_diagnostic_but_not_held_automation_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frames: _Frames,
    automation: bool,
    partial: str,
    held: bool,
) -> None:
    """Composing a diagnostic must not expose the token that progress was holding."""

    async def fail_after_progress() -> None:
        await asyncio.wait_for(_until(_shown_by(frames, "inspect" if held else partial)), timeout=5)
        await _explode()

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=["calculator"],
        scripts={
            "default": [
                calls(tool_call("calculate", "inspect", action="multiply", a=6, b=7)),
                [ProviderTextDelta(partial), Await(fail_after_progress)],
            ],
        },
    )
    request = _plain_request(_target())
    if automation:
        request = _auditable_schedule(request, visible=True)
    assert await turn.runner.generate_response(request) == Owned()

    wire = visible_content_from_content(turn.homeserver.writes[-1])
    assert turn.homeserver.statuses[-1] == STREAM_STATUS_COMPLETED
    assert wire[AI_RUN_METADATA_KEY]["status"] == "error"
    assert wire[LIVE_CHECKPOINT_KEY] == {"sid": frames.sent[-1]["sid"], "seq": frames.sent[-1]["seq"]}
    assert "model exploded" in wire["body"]
    [entry] = _trace_events(wire)
    assert "42" in entry["result_preview"]
    assert not turn.homeserver.audits
    assert not await turn.pending()
    if held:
        assert all(partial.casefold() not in body.casefold() for body in turn.homeserver.bodies)
        assert not _shown_by(frames, partial)()
    else:
        assert partial in wire["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result_kind", ["ordinary", "clipped_job", "saved_job", "untrusted_job"])
async def test_live_frames_use_saved_previews_and_keep_job_handles(
    tmp_path: Path,
    frames: _Frames,
    result_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live frames keep the configured caps except for recovering an otherwise lost job handle."""
    config = _config(tmp_path)
    config.defaults.tool_trace_preview.max_args_chars = 12
    result_cap = 200 if result_kind == "saved_job" else 12
    config.defaults.tool_trace_preview.max_result_chars = result_cap
    records = _records()
    started = ReportedCall(
        tool_call_id="call-1",
        tool_name="shell",
        tool_args={"command": "python report.py", "api_key": "test-arg-credential"},
    )
    handle = {"job_id": "a" * 32, "tool": "shell", "status": "running"}
    unredacted_handle = (
        {**handle, "tool": "https://alice:demo-password@host.test/path", "status": "api_key=preview-demo-key"}
        if result_kind == "untrusted_job"
        else handle
    )
    result = (
        "ordinary output " * 110_000
        if result_kind == "ordinary"
        else json.dumps({**unredacted_handle, "summary": "API_KEY=test-result-credential", "summary_truncated": False})
    )
    if result_kind == "untrusted_job":
        redact_preview = events_module._redact_preview
        parse_handle = frames_module._parse_job_handle

        def check_preview(text: str) -> str:
            # Even the safe recovered handle must bypass the preview cache.
            assert handle["job_id"] not in text
            return redact_preview(text)

        def check_handle(text: str) -> str | None:
            assert not any(secret in text for secret in ("demo-password", "preview-demo-key", "test-result-credential"))
            return parse_handle(text)

        monkeypatch.setattr(events_module, "_redact_preview", check_preview)
        monkeypatch.setattr(frames_module, "_parse_job_handle", check_handle)

    completed = ReportedCall(started.tool_call_id, started.tool_name, started.tool_args, result=result)
    stream = _stream("Working", 0.05, ToolStarted(started), 0.05, ToolCompleted(completed), 0.05)
    completion = await _run(config, stream, records, _Edits())

    entries = [state[0] for state in _tool_states(frames.sent) if state]
    assert entries[0]["type"] == "tool_call_started"
    assert entries[-1]["type"] == "tool_call_completed"
    assert all(entry["args_preview"] == "command=pyt…" and entry["truncated"] is True for entry in entries)
    (stored_entry,) = completion.span.tool_trace
    stored = serialize_tool_trace_entry(stored_entry, include_internal=True)
    assert stored["tool_call_id"] == entries[-1]["tool_call_id"] == started.tool_call_id
    assert stored["args_preview"] == "command=pyt…"
    expected_result = (
        result.replace("test-result-credential", "***redacted***")
        if result_kind == "saved_job"
        else f"{result[: result_cap - 1]}…"
    )
    assert stored["result_preview"] == expected_result
    assert stored["truncated"] is True
    live_result = entries[-1]["result_preview"]
    if result_kind == "untrusted_job":
        handle = {**handle, "tool": "https://***@host.test/path", "status": "api_key=***redacted***"}
    if result_kind in {"clipped_job", "untrusted_job"}:
        assert json.loads(live_result) == handle
    else:
        assert live_result == expected_result
    if result_kind != "ordinary":
        (bare,) = fitted_tools((entries[-1],), bare=1)
        assert json.loads(bare["result_preview"]) == handle
        assert bare["clipped"] is True


@pytest.mark.asyncio
async def test_a_failed_call_says_so_in_frames_and_the_final_event(tmp_path: Path, frames: _Frames) -> None:
    """A client draws a failed call as failed from its entry, live and once the reply ends."""
    records, edits = _records(), _Edits()
    started = ReportedCall(tool_call_id="call-1", tool_name="schedule", tool_args={})
    failed = ReportedCall(
        tool_call_id="call-1",
        tool_name="schedule",
        tool_args={},
        result="Missing when",
        is_error=True,
    )
    stream = _stream("Scheduling", 0.05, ToolStarted(started), 0.05, ToolCompleted(failed), 0.05, " done", 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits)

    entries = [state[0] for state in _tool_states(frames.sent) if state]
    assert "is_error" not in entries[0]
    assert entries[-1]["is_error"] is True
    assert completion.span.tool_trace[0].is_error is True


def _tool_states(sent: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The tools document each frame left, applying snapshots and tools deltas in order."""
    tools: list[dict[str, Any]] = []
    states = []
    for frame in sent:
        if "snapshot" in frame:
            tools = list(frame["snapshot"]["tools"])
        elif "tools" in frame["delta"]:
            change = frame["delta"]["tools"]
            tools = (tools + [{}] * change["len"])[: change["len"]]
            for index, entry in change["set"]:
                tools[index] = entry
        states.append(list(tools))
    return states


def _running_shell(*between: float | ToolProgress) -> AsyncIterator[Any]:
    started = ReportedCall(tool_call_id="call-1", tool_name="run_shell_command", tool_args={"command": "make"})
    completed = ReportedCall(
        tool_call_id="call-1",
        tool_name="run_shell_command",
        tool_args={"command": "make"},
        result="built",
    )
    return _stream(
        "Building",
        0.05,
        ToolStarted(started),
        0.05,
        *between,
        ToolCompleted(completed),
        0.05,
        " done",
        0.05,
    )


@pytest.mark.asyncio
async def test_a_running_tool_shows_its_latest_output_in_frames_only(tmp_path: Path, frames: _Frames) -> None:
    """A running call's reported output rides in its frame entry until it completes; no write keeps it."""
    records, edits = _records(), _Edits()
    stream = _running_shell(ToolProgress("call-1", "step 1"), 0.05, ToolProgress("call-1", "x" * 1000), 0.05)
    await _run(_config(tmp_path), stream, records, edits)

    entries = [state[0] for state in _tool_states(frames.sent) if state]
    shown = [entry.get("progress") for entry in entries]
    assert "progress" not in entries[0]
    assert "step 1" in shown
    assert "x" * 1000 in shown
    assert entries[-1]["type"] == "tool_call_completed"
    assert "progress" not in entries[-1]
    written = [write.content for write in records.writes if write.content is not None] + edits.contents
    assert all('"progress"' not in json.dumps(content) for content in written)


@pytest.mark.asyncio
async def test_a_continued_reply_shows_a_running_calls_output_in_frames(tmp_path: Path, frames: _Frames) -> None:
    """Work resumed after an approval shows a running call's output in the reply it continues."""
    config = _config(tmp_path)
    started = [ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", tool_call_id="call-1")]
    chunk = StructuredStreamChunk(
        content="Approved.\n\n🔧 `run_shell_command` [1] ⏳",
        tool_trace=started,
        tool_progress={"call-1": "step 1"},
    )
    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=_Edits().edit)):
        async with stream_progress_edits(
            make_matrix_client_mock(user_id="@mindroom_code:localhost"),
            MessageTarget.resolve(_ROOM_ID, None, "$question"),
            config,
            runtime_paths_for(config),
            provenance=UNRESTRICTED_OUTPUT,
            event_id="$answer",
            show_tool_calls=True,
            **FakeReplyRecords().progress_hooks(),
        ) as publish:
            await publish(chunk)
            await asyncio.sleep(0.1)

    entries = [state[0] for state in _tool_states(frames.sent) if state]
    assert any(entry.get("progress") == "step 1" for entry in entries)


@pytest.mark.asyncio
async def test_hidden_tool_calls_show_no_output(tmp_path: Path, frames: _Frames) -> None:
    """A reply that hides its tool calls shows none of their output either."""
    records, edits = _records(), _Edits()
    await _run(
        _config(tmp_path),
        _running_shell(ToolProgress("call-1", "step 1"), 0.05),
        records,
        edits,
        show_tool_calls=False,
    )

    assert all(state == [] for state in _tool_states(frames.sent))


def _encrypted_client() -> nio.AsyncClient:
    client = make_matrix_client_mock(user_id="@mindroom_code:localhost")
    client.rooms[_ROOM_ID].encrypted = True
    return client


@pytest.mark.asyncio
async def test_a_silent_draft_is_withheld_when_a_hook_is_enabled_during_frame_encryption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live hook gate still applies after key sharing waits on an already captured draft."""
    draft = "A private draft."
    encrypting = asyncio.Event()
    hook_enabled = asyncio.Event()
    frame_processed = asyncio.Event()
    client = _encrypted_client()

    async def encrypt(_room_id: str, _event_type: str, frame: dict[str, object], **_kwargs: object) -> dict[str, str]:
        if draft in json.dumps(frame):
            encrypting.set()
            await hook_enabled.wait()
            return {"ciphertext": "draft"}
        return {"ciphertext": "placeholder"}

    async def send_frame(
        client: nio.AsyncClient,
        room_id: str,
        frame: dict[str, object],
        *,
        transaction_id: str,
        withhold: Callable[[], bool] | None,
    ) -> LiveSendOutcome:
        outcome = await send_live_frame(client, room_id, frame, transaction_id=transaction_id, withhold=withhold)
        if draft in json.dumps(frame):
            assert outcome is LiveSendOutcome.WITHHELD
            frame_processed.set()
        return outcome

    async def stream() -> AsyncIterator[TextDelta]:
        yield TextDelta(draft)
        await asyncio.wait_for(encrypting.wait(), timeout=5)
        hook_enabled.set()
        await asyncio.wait_for(frame_processed.wait(), timeout=5)

    client.room_encrypt = AsyncMock(side_effect=encrypt)
    client.room_send_ephemeral = AsyncMock(return_value=nio.RoomSendEphemeralResponse(_ROOM_ID))
    monkeypatch.setattr(streaming_module, "homeserver_relays_live_frames", AsyncMock(return_value=True))
    monkeypatch.setattr(publisher_module, "send_live_frame", send_frame)
    completion = await _run(
        _config(tmp_path),
        stream(),
        _records(),
        _Edits(),
        placeholder_event_id="$live",
        client=client,
        withhold_draft=hook_enabled.is_set,
    )

    assert all(
        call.args[2]["encrypted"]["ciphertext"] != "draft" for call in client.room_send_ephemeral.await_args_list
    )
    assert completion.span.text == draft


def _busy_calls(count: int) -> list[float | ToolStarted | ToolCompleted]:
    """``count`` completed calls, each with long arguments and a long result."""
    chunks: list[float | ToolStarted | ToolCompleted] = []
    for index in range(count):
        args = {f"arg{key}": f"{index}-{key}-" + "a" * 300 for key in range(4)}
        call = ReportedCall(tool_call_id=f"call-{index}", tool_name="run_shell_command", tool_args=args)
        done = ReportedCall(
            tool_call_id=f"call-{index}",
            tool_name="run_shell_command",
            tool_args=args,
            result=f"{index}: " + "r" * 2000,
        )
        chunks += [ToolStarted(call), 0.001, ToolCompleted(done)]
    return chunks


@pytest.mark.asyncio
async def test_a_tool_heavy_turn_keeps_its_frames_within_the_size_limit(
    tmp_path: Path,
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hundreds of calls with long previews cut the previews in frames instead of stopping them; writes keep them whole."""
    monkeypatch.setattr(publisher_module, "_SNAPSHOT_INTERVAL_SECONDS", 0.1)
    client = _encrypted_client()
    records, edits = _records(), _Edits()
    stream = _stream("Working", *_busy_calls(200), 0.05, " done", 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits, client=client)

    assert all(frame_fits(client, _ROOM_ID, frame, event_type=LIVE_EVENT_TYPE) for frame in frames.sent)
    assert sum("snapshot" in frame for frame in frames.sent) > 2
    shown = _tool_states(frames.sent)[-1]
    assert len(shown) == 200
    # The oldest calls lost their previews and the newest kept them cut; every changed entry says so.
    assert "result_preview" not in shown[0]
    assert shown[-1]["result_preview"].endswith("…")
    assert len(shown[-1]["result_preview"]) == 200
    assert all(entry["clipped"] is True for entry in shown)
    written = edits.contents
    for content in written:
        events = content["io.mindroom.tool_trace"]["events"]
        assert all("clipped" not in event and len(event["result_preview"]) > 200 for event in events)
    assert len(completion.span.tool_trace) == 200


def _entry(index: int) -> dict[str, object]:
    return {
        "type": "tool_call_completed",
        "tool_name": "run_shell_command",
        "args_preview": f"{index} " + "a" * 1200,
        "result_preview": f"{index} " + "r" * 500,
        "tool_call_id": f"call-{index}",
    }


@pytest.mark.asyncio
async def test_frames_drop_the_oldest_previews_only_at_a_snapshot(
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deltas keep the fit of the last snapshot, so each carries only its new call; a snapshot fits again."""
    monkeypatch.setattr(publisher_module, "_SNAPSHOT_INTERVAL_SECONDS", float("inf"))
    client = _encrypted_client()
    publisher = LivePublisher(client=client, room_id=_ROOM_ID)

    def docs(count: int) -> LiveDocs:
        return LiveDocs(
            md="text",
            reasoning="",
            tools=tuple(_entry(index) for index in range(count)),
            status="streaming",
            activity="",
        )

    await publisher._send_next("$reply", docs(60))
    assert publisher.bare == 0
    for count in range(61, 160):
        await publisher._send_next("$reply", docs(count))
        assert [index for index, _ in frames.sent[-1]["delta"]["tools"]["set"]] == [count - 1]
    assert publisher.bare == 0

    publisher.last_snapshot_at = float("-inf")
    await publisher._send_next("$reply", docs(160))
    snapshot = frames.sent[-1]["snapshot"]["tools"]
    assert publisher.bare > 0
    assert frame_fits(client, _ROOM_ID, frames.sent[-1], event_type=LIVE_EVENT_TYPE)
    # The fewest previews dropped: keeping one more would not fit.
    one_more = {**frames.sent[-1], "snapshot": {**frames.sent[-1]["snapshot"]}}
    one_more["snapshot"]["tools"] = list(fitted_tools(docs(160).tools, bare=publisher.bare - 1))
    assert not frame_fits(client, _ROOM_ID, one_more, event_type=LIVE_EVENT_TYPE)
    assert [("args_preview" in entry) for entry in snapshot] == [False] * publisher.bare + [True] * (
        160 - publisher.bare
    )

    bare = publisher.bare
    await publisher._send_next("$reply", docs(161))
    assert [index for index, _ in frames.sent[-1]["delta"]["tools"]["set"]] == [160]
    assert publisher.bare == bare


@pytest.mark.asyncio
async def test_a_delta_too_big_for_the_estimate_becomes_a_fitted_snapshot_or_goes_out_as_is(
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized delta is replaced by a snapshot that fits; when none fits, the delta goes out and the fit stays."""
    monkeypatch.setattr(publisher_module, "_SNAPSHOT_INTERVAL_SECONDS", float("inf"))
    publisher = LivePublisher(client=_encrypted_client(), room_id=_ROOM_ID)

    def docs(count: int) -> LiveDocs:
        return LiveDocs(
            md="text",
            reasoning="",
            tools=tuple(_entry(index) for index in range(count)),
            status="streaming",
            activity="",
        )

    await publisher._send_next("$reply", docs(10))
    # Deltas look too big; snapshots fit once the oldest five lost their previews.
    monkeypatch.setattr(
        publisher,
        "_fits",
        lambda frame: "snapshot" in frame and "args_preview" not in frame["snapshot"]["tools"][4],
    )
    await publisher._send_next("$reply", docs(11))
    assert "snapshot" in frames.sent[-1]
    assert frames.sent[-1]["seq"] == 1
    assert publisher.bare == 5

    # Nothing fits: the delta goes out as it is, and the fit is not widened by the failed search.
    monkeypatch.setattr(publisher, "_fits", lambda _frame: False)
    await publisher._send_next("$reply", docs(12))
    assert [index for index, _ in frames.sent[-1]["delta"]["tools"]["set"]] == [11]
    assert publisher.bare == 5

    # A failed send makes the next frame a snapshot.
    monkeypatch.setattr(publisher, "_fits", lambda _frame: True)
    frames.outcomes = [LiveSendOutcome.RETRY]
    await publisher._send_next("$reply", docs(13))
    await publisher._send_next("$reply", docs(13))
    assert "snapshot" in frames.sent[-1]


@pytest.mark.asyncio
async def test_reasoning_before_the_answer_streams_over_the_placeholder(tmp_path: Path, frames: _Frames) -> None:
    """A model that thinks before it answers shows its reasoning live over the reply's Thinking placeholder."""
    records, edits = _records(), _Edits()
    stream = _stream(ReasoningDelta("Comparing the two caches"), 0.1, "Answer", 0.05)
    completion = await _run(_config(tmp_path), stream, records, edits, placeholder_event_id="$placeholder")

    first = frames.sent[0]
    assert first["reply"] == "$placeholder"
    assert first["snapshot"]["md"] == ""
    assert first["snapshot"]["reasoning"] == "Comparing the two caches"
    assert (completion.reasoning_content or {})["text"] == "Comparing the two caches"


def _warmup(phase: str) -> WorkerProgressEvent:
    return WorkerProgressEvent(
        tool_name="shell",
        function_name="run",
        progress=WorkerReadyProgress(
            phase=phase,
            worker_key="worker-a",
            backend_name="kubernetes",
            elapsed_seconds=2.0,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
async def test_a_checkpoint_clears_a_finished_worker_warmup(tmp_path: Path) -> None:
    """Once the worker is ready, the next checkpoint drops its warm-up line, even while the tool keeps running."""
    records, edits = _records(), _Edits()

    async def stream() -> AsyncIterator[Any]:
        pump = get_worker_progress_pump()
        assert pump is not None
        pump.queue.put_nowait(_warmup("cold_start"))
        await asyncio.sleep(0.3)
        pump.queue.put_nowait(_warmup("ready"))
        await asyncio.sleep(0.4)
        yield TextDelta("done")

    await _run(_config(tmp_path, update_interval=0.1), stream(), records, edits, placeholder_event_id="$placeholder")

    warm = [index for index, content in enumerate(edits.contents) if "io.mindroom.warmup_suffix" in content]
    assert warm
    cleared = [content for content in edits.contents[warm[-1] + 1 :] if "io.mindroom.warmup_suffix" not in content]
    assert cleared
    assert cleared[0]["body"] == "Thinking..."


@pytest.mark.asyncio
@pytest.mark.usefixtures("frames")
async def test_a_frame_loop_error_ends_frames() -> None:
    """A bug while building a frame ends frames for the reply, so its edits fall back to the ordinary cadence."""
    publisher = LivePublisher(client=make_matrix_client_mock(), room_id=_ROOM_ID)

    def broken() -> None:
        raise RuntimeError

    stopped: list[bool] = []
    await publisher.run(current=broken, on_tick=lambda: None, on_stopped=lambda: stopped.append(True))

    assert publisher.running is False
    assert stopped == [True]


@pytest.mark.asyncio
async def test_ticks_of_an_unchanged_reply_render_its_markdown_once(
    tmp_path: Path,
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each 100 ms tick builds the reply's live state, so an unchanged reply reuses its rendered Markdown."""
    rendered: list[str] = []
    render = visible_markdown

    def counting(
        config: Config,
        runtime_paths: object,
        text: str,
        *,
        allowed_entity_names: Collection[str] | None = None,
    ) -> str:
        rendered.append(text)
        return render(config, runtime_paths, text, allowed_entity_names=allowed_entity_names)

    monkeypatch.setattr(streaming_module, "visible_markdown", counting)
    records, edits = _records(), _Edits()
    await _run(_config(tmp_path), _stream("Hello", 0.3, " world", 0.3), records, edits)

    assert len(frames.sent) >= 2
    assert rendered.count("Hello") == 1
    assert rendered.count("Hello world") <= 2


@pytest.mark.asyncio
async def test_a_failing_send_is_not_repeated_every_tick(tmp_path: Path, frames: _Frames) -> None:
    """While sends fail at once, as through a proxy during a homeserver restart, frames back off instead of resending."""
    frames.outcomes = [LiveSendOutcome.RETRY] * 100
    records, edits = _records(), _Edits()
    await _run(_config(tmp_path), _stream("Hello", 0.3), records, edits, placeholder_event_id="$placeholder")

    assert 1 <= len(frames.sent) <= 2


@pytest.mark.asyncio
async def test_stopped_frames_catch_up_at_once(tmp_path: Path, frames: _Frames) -> None:
    """When frames stop, refused or too large to send, the durable reply catches up at once instead of at the checkpoint."""
    frames.outcomes = [LiveSendOutcome.SENT, LiveSendOutcome.STOP]
    records, edits = _records(), _Edits()

    async def stream() -> AsyncIterator[TextDelta]:
        yield TextDelta("Hello")
        await asyncio.wait_for(_until(lambda: len(frames.sent) == 1), timeout=5)
        yield TextDelta(" world")
        await asyncio.wait_for(_until(lambda: len(frames.sent) == 2 and bool(edits.contents)), timeout=5)
        yield TextDelta(" again")

    await _run(_config(tmp_path, update_interval=60), stream(), records, edits)

    assert len(frames.sent) == 2
    assert edits.contents[0]["body"].startswith("Hello world")
    assert edits.contents[0]["io.mindroom.live_checkpoint"] == {"sid": frames.sent[0]["sid"], "seq": 1}


@pytest.mark.asyncio
async def test_progress_edits_carry_reasoning_once_frames_stop(tmp_path: Path, frames: _Frames) -> None:
    """Frames that stop for good leave reasoning to the progress edits, so the reply keeps showing it."""
    frames.outcomes = [LiveSendOutcome.SENT, LiveSendOutcome.STOP]
    records, edits = _records(), _Edits()

    async def stream() -> AsyncIterator[TextDelta | ReasoningDelta]:
        yield TextDelta("Hello")
        await asyncio.wait_for(_until(lambda: len(frames.sent) == 1), timeout=5)
        yield ReasoningDelta("Checking the cache")
        await asyncio.wait_for(_until(lambda: len(frames.sent) == 2 and bool(edits.contents)), timeout=5)
        yield TextDelta(" world")
        yield TextDelta(" again")

    await _run(_config(tmp_path, update_interval=60), stream(), records, edits)

    assert len(frames.sent) == 2
    assert edits.contents
    reasoning = edits.contents[-1]["io.mindroom.reasoning"]
    assert reasoning["text"] == "Checking the cache"
    assert reasoning["duration_ms"] >= 0
    assert reasoning["segments"][0]["start"] == 0


@pytest.mark.asyncio
async def test_reasoning_alone_reaches_a_placeholder_once_frames_stop(tmp_path: Path, frames: _Frames) -> None:
    """Before any answer text, stopped frames still hand the reasoning to the placeholder, and it keeps growing there."""
    frames.outcomes = [LiveSendOutcome.STOP]
    records, edits = _records(), _Edits()
    config = _config(tmp_path, update_interval=0.01, min_update_interval=0.01, interval_ramp_seconds=0)

    def has_reasoning(text: str) -> bool:
        return any(content.get("io.mindroom.reasoning", {}).get("text") == text for content in edits.contents)

    async def stream() -> AsyncIterator[TextDelta | ReasoningDelta]:
        yield ReasoningDelta("Checking")
        await asyncio.wait_for(_until(lambda: len(frames.sent) == 1 and has_reasoning("Checking")), timeout=5)
        await asyncio.sleep(0.03)  # Clear the 10 ms edit throttle after the catch-up edit.
        yield ReasoningDelta(" the cache")
        await asyncio.wait_for(_until(lambda: has_reasoning("Checking the cache")), timeout=5)
        yield TextDelta("Answer")

    await _run(config, stream(), records, edits, placeholder_event_id="$placeholder")

    shown = [content["io.mindroom.reasoning"]["text"] for content in edits.contents if "Answer" not in content["body"]]
    assert shown[0] == "Checking"
    assert shown[-1] == "Checking the cache"


@pytest.mark.asyncio
async def test_without_frames_progress_edits_carry_reasoning_but_the_first_send_does_not(tmp_path: Path) -> None:
    """With frames switched off, edits carry the reasoning so far; the create leaves it to them."""
    records, edits = _records(), _Edits()
    config = _config(
        tmp_path,
        live_frames=False,
        update_interval=0.01,
        min_update_interval=0.01,
        interval_ramp_seconds=0,
    )

    async def stream() -> AsyncIterator[TextDelta | ReasoningDelta]:
        yield ReasoningDelta("Checking the cache")
        yield TextDelta("Hello")
        await asyncio.wait_for(_until(lambda: any(write.kind == "create" for write in records.writes)), timeout=5)
        await asyncio.sleep(0.03)  # Clear the 10 ms edit throttle after the create.
        yield TextDelta(" world")
        await asyncio.wait_for(_until(lambda: bool(edits.contents)), timeout=5)
        yield TextDelta(" again")

    await _run(config, stream(), records, edits)

    (create,) = [write for write in records.writes if write.kind == "create"]
    assert create.content is not None
    assert "io.mindroom.reasoning" not in create.content
    assert edits.contents
    assert all(content["io.mindroom.reasoning"]["text"] == "Checking the cache" for content in edits.contents)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_refuses_write", [False, True], ids=["task-cancelled", "write-refused"])
async def test_a_terminal_update_cancelled_before_it_is_recorded_keeps_what_frames_showed(
    tmp_path: Path,
    frames: _Frames,
    journal_store: EventJournalStore,
    stop_refuses_write: bool,
) -> None:
    """Record what frames showed whether Stop cancels the task or wins the terminal transaction first."""
    records, edits = _records(), _Edits()
    transforming = asyncio.Event()
    principal = journal_store.principal("code@alice")

    async def transform(*, response_text: str, **_kwargs: object) -> SimpleNamespace:
        if stop_refuses_write:
            handle = current_span()
            assert handle is not None
            # Commit the Stop without running its post-commit cancellation effect yet.
            stopped = await principal.replies.stop(handle.reply_id, receipt_order=1, now_ns=2)
            assert stopped is not None
            assert stopped.transition.reply is not None
            assert stopped.transition.reply.unapplied_stop
            return SimpleNamespace(response_text=response_text)
        transforming.set()
        await asyncio.Event().wait()
        raise AssertionError

    gateway = _delivery_gateway(tmp_path, principal)
    gateway.deps.response_hooks.apply_final_response_transform.side_effect = transform

    async def respond() -> None:
        async with _reply_span(principal):
            completion = await _run(
                _config(tmp_path, update_interval=60),
                _stream("Hello", 0.05, " world", 0.05),
                records,
                edits,
            )
            outcome = await gateway.deliver_final(_stream_request(completion))
            assert outcome.ending == Cancelled("user_stop")
            assert await principal.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL) is None

    if stop_refuses_write:
        await respond()
    else:
        response = asyncio.create_task(respond())
        await asyncio.wait_for(transforming.wait(), timeout=5)
        response.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response

    assert any("world" in json.dumps(frame) for frame in frames.sent)
    assert [write.kind for write in records.writes] == ["create", "shown_live"]
    assert render_body(records.writes[-1].progress.presentation)[0] == "Hello world"


async def _until(condition: Callable[[], bool]) -> None:
    while not condition():  # noqa: ASYNC110
        await asyncio.sleep(0.01)


def _shown_by(frames: _Frames, text: str) -> Callable[[], bool]:
    return lambda: any(text in json.dumps(frame) for frame in frames.sent)


@pytest.mark.asyncio
@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("live", "refuse_final"),
    [
        pytest.param(True, False, id="frames"),
        pytest.param(False, False, id="no-frames"),
        pytest.param(True, True, id="frozen-retry"),
    ],
)
async def test_approval_final_acknowledges_the_last_live_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frames: _Frames,
    live: bool,
    refuse_final: bool,
) -> None:
    """The resumed FINAL freezes the frame watermark even before the next durable progress checkpoint is due."""

    async def wait_for_frame(text: str) -> None:
        if live:
            await asyncio.wait_for(_until(_shown_by(frames, text)), timeout=5)

    first, later = "First portion.", " Later finding."
    resumed = [
        ProviderTextDelta(first),
        Await(lambda: wait_for_frame(first)),
        ProviderTextDelta(later),
        Await(lambda: wait_for_frame(later)),
        *answer(first + later)[-2:],
    ]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), resumed]},
    )
    turn.bot.config.defaults.streaming.live_frames = live
    turn.bot.config.defaults.streaming.update_interval = 60
    turn.homeserver.fail_completed = int(refuse_final)
    await _respond_auto_approved(turn, _plain_request(_target()))

    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    frozen = visible_content_from_content(final.payload)
    assert str(frozen["body"]).endswith(first + later)
    if live:
        frame = frames.sent[-1]
        checkpoint = {"sid": frame["sid"], "seq": frame["seq"]}
        [*_, last_progress] = [
            visible_content_from_content(write)
            for write in turn.homeserver.writes
            if write.get(STREAM_STATUS_KEY) == STREAM_STATUS_STREAMING
        ]
        assert last_progress.get(LIVE_CHECKPOINT_KEY, {}).get("seq", -1) < checkpoint["seq"]
        assert frozen[LIVE_CHECKPOINT_KEY] == checkpoint
    else:
        assert frames.sent == []
        assert LIVE_CHECKPOINT_KEY not in frozen

    if refuse_final:
        # The approval's recovery loop already retried the refused send by the time it settled.
        sender = turn.bot.client.room_send
        assert isinstance(sender, AsyncMock)
        refused, retried = [
            call.kwargs
            for call in sender.await_args_list
            if call.kwargs["content"].get(STREAM_STATUS_KEY) == STREAM_STATUS_COMPLETED
        ]
        assert refused["tx_id"] == retried["tx_id"]
        assert visible_content_from_content(refused["content"])[LIVE_CHECKPOINT_KEY] == frozen[LIVE_CHECKPOINT_KEY]
    assert turn.homeserver.statuses[-1] == STREAM_STATUS_COMPLETED
    wire = visible_content_from_content(turn.homeserver.writes[-1])
    assert wire.get(LIVE_CHECKPOINT_KEY) == frozen.get(LIVE_CHECKPOINT_KEY)


async def _until_stopped(*chunks: str, ready: Callable[[], bool] | None = None) -> AsyncIterator[Any]:
    """Yield ``chunks``, then wait forever, as a model the user stops; ``ready`` holds the last chunk back."""
    for chunk in chunks[:-1]:
        yield TextDelta(chunk)
        await asyncio.sleep(0.05)
    if ready is not None:
        await asyncio.wait_for(_until(ready), timeout=5)
    yield TextDelta(chunks[-1])
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("frames_state", ["switched off", "none sent yet"])
async def test_a_reply_ending_early_without_a_frame_records_nothing_more(
    tmp_path: Path,
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
    frames_state: str,
) -> None:
    """Without a frame shown, the records keep what the edits wrote, so the note goes below the last edit."""
    if frames_state == "none sent yet":
        monkeypatch.setattr(publisher_module, "_FRAME_INTERVAL_SECONDS", 30.0)
    config = _config(
        tmp_path,
        update_interval=60,
        interval_ramp_seconds=0,
        max_idle=30,
        live_frames=frames_state == "none sent yet",
    )
    records, edits = _records(), _Edits()
    stream = _until_stopped("Hello", " world", ready=lambda: bool(records.writes))
    response = asyncio.create_task(_run(config, stream, records, edits))
    await asyncio.sleep(0.2)
    response.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert frames.sent == []
    assert edits.contents == []
    assert [write.kind for write in records.writes] == ["create"]


@pytest.mark.asyncio
async def test_frames_that_stopped_on_their_own_record_no_text_nothing_showed(tmp_path: Path, frames: _Frames) -> None:
    """Once frames stop and an edit caught up with them, an early end records nothing that neither showed."""
    frames.outcomes = [LiveSendOutcome.SENT, LiveSendOutcome.STOP]
    config = _config(tmp_path, update_interval=60, interval_ramp_seconds=0.001, max_idle=30)
    records, edits = _records(), _Edits()
    caught_up = lambda: any(content["body"] == "Hello world" for content in edits.contents)  # noqa: E731
    stream = _until_stopped("Hello", " world", " unseen", ready=caught_up)
    response = asyncio.create_task(_run(config, stream, records, edits))
    await asyncio.wait_for(_until(caught_up), timeout=5)
    await asyncio.sleep(0.2)
    response.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response

    assert len(frames.sent) == 2
    assert not any("unseen" in json.dumps(frame) for frame in frames.sent)
    assert not any("unseen" in content["body"] for content in edits.contents)
    assert not any("unseen" in render_body(write.progress.presentation)[0] for write in records.writes)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_early", [True, False])
async def test_a_continued_reply_left_early_keeps_what_frames_showed(
    tmp_path: Path,
    frames: _Frames,
    ended_early: bool,
) -> None:
    """Work resumed after an approval and then stopped leaves the records holding the text its frames showed.

    Work that ends normally records nothing more: its caller's terminal update follows.
    """
    config = _config(tmp_path, update_interval=60)
    records = FakeReplyRecords()

    async def building() -> None:
        async with stream_progress_edits(
            make_matrix_client_mock(user_id="@mindroom_code:localhost"),
            MessageTarget.resolve(_ROOM_ID, None, "$question"),
            config,
            runtime_paths_for(config),
            provenance=UNRESTRICTED_OUTPUT,
            event_id="$answer",
            show_tool_calls=True,
            **records.progress_hooks(),
        ) as publish:
            await publish(StructuredStreamChunk(content="Approved."))
            await asyncio.wait_for(_until(_shown_by(frames, "Approved.")), timeout=5)
            await publish(StructuredStreamChunk(content="Approved. Building now"))
            await asyncio.wait_for(_until(_shown_by(frames, "Building now")), timeout=5)
            if ended_early:
                raise asyncio.CancelledError

    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=_Edits().edit)):
        if ended_early:
            with pytest.raises(asyncio.CancelledError):
                await building()
        else:
            await building()

    if not ended_early:
        assert [write.kind for write in records.writes] == ["progress", "progress_delivered"]
        return
    assert [write.kind for write in records.writes] == ["progress", "progress_delivered", "shown_live"]
    assert render_body(records.writes[-1].progress.presentation)[0] == "Approved. Building now"


@pytest.mark.asyncio
async def test_frames_are_recorded_only_after_the_edit_in_flight_landed(tmp_path: Path, frames: _Frames) -> None:
    """An early end waits for the progress edit in flight, then records what frames showed past it."""
    config = _config(tmp_path, update_interval=0.2)
    records = FakeReplyRecords()
    edits = _Edits()
    in_flight = asyncio.Event()
    release = asyncio.Event()

    async def edit(*args: Any, **kwargs: Any) -> DeliveredMatrixEvent:  # noqa: ANN401
        if edits.contents:
            in_flight.set()
            await release.wait()
        return await edits.edit(*args, **kwargs)

    async def stopped_while_a_checkpoint_is_in_flight() -> None:
        async with stream_progress_edits(
            make_matrix_client_mock(user_id="@mindroom_code:localhost"),
            MessageTarget.resolve(_ROOM_ID, None, "$question"),
            config,
            runtime_paths_for(config),
            provenance=UNRESTRICTED_OUTPUT,
            event_id="$answer",
            show_tool_calls=True,
            **records.progress_hooks(),
        ) as publish:
            await publish(StructuredStreamChunk(content="Approved."))
            await asyncio.wait_for(_until(_shown_by(frames, "Approved.")), timeout=5)
            await publish(StructuredStreamChunk(content="Approved. Building"))
            # The checkpoint edit stays in flight while frames show more.
            await asyncio.wait_for(in_flight.wait(), timeout=5)
            await publish(StructuredStreamChunk(content="Approved. Building now"))
            # The delta frame carries only the new words.
            await asyncio.wait_for(_until(_shown_by(frames, " now")), timeout=5)
            asyncio.get_running_loop().call_later(0.05, release.set)
            raise asyncio.CancelledError

    with (
        patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=edit)),
        pytest.raises(asyncio.CancelledError),
    ):
        await stopped_while_a_checkpoint_is_in_flight()

    kinds = [write.kind for write in records.writes]
    assert kinds == ["progress", "progress_delivered", "progress", "progress_delivered", "shown_live"]
    assert edits.contents[-1]["body"] == "Approved. Building"
    assert render_body(records.writes[-1].progress.presentation)[0] == "Approved. Building now"


@pytest.mark.asyncio
async def test_running_tool_emits_started_at_in_live_frames_only_never_in_durable_writes(
    tmp_path: Path,
    frames: _Frames,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running tool carries `started_at` on `io.mindroom.live` frames, drops it on completion, and never persists it."""
    monkeypatch.setattr("mindroom.tool_system.events.time.time", lambda: 1762790123.5)
    records, edits = _records(), _Edits()
    stream = _running_shell(ToolProgress("call-1", "step 1"), 0.05)
    await _run(_config(tmp_path), stream, records, edits)

    entries = [state[0] for state in _tool_states(frames.sent) if state]
    running_entries = [entry for entry in entries if entry["type"] == "tool_call_started"]
    assert running_entries
    assert all(entry["started_at"] == 1762790123.5 for entry in running_entries)
    assert entries[-1]["type"] == "tool_call_completed"
    assert "started_at" not in entries[-1]
    written = [write.content for write in records.writes if write.content is not None] + edits.contents
    assert all('"started_at"' not in json.dumps(content) for content in written)

    started_entry = ToolTraceEntry(
        type="tool_call_started",
        tool_name="bash",
        args_preview="command=ls",
        tool_call_id="call-1",
        started_at=1762790123.5,
    )
    assert "started_at" not in serialize_tool_trace_entry(started_entry, include_internal=False)
    assert "started_at" not in serialize_tool_trace_entry(started_entry, include_internal=True)


def test_sync_live_tools_cache_key_tracks_started_at(tmp_path: Path) -> None:
    """Changing `started_at` on a running trace entry invalidates `_live_tool_cache`."""
    config = _config(tmp_path)
    records = _records()
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(_ROOM_ID, None, "$question"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **records.hooks(),
    )
    entry = ToolTraceEntry(type="tool_call_started", tool_name="bash", tool_call_id="c1", started_at=None)
    streaming._presentation.append_tool_trace(entry)
    assert "started_at" not in streaming._sync_live_tools(tuple(streaming.tool_trace))[0]

    entry.started_at = 1001.25
    streaming._presentation.tool_trace_version += 1
    assert streaming._sync_live_tools(tuple(streaming.tool_trace))[0]["started_at"] == 1001.25

    entry.type = "tool_call_completed"
    streaming._presentation.tool_trace_version += 1
    assert "started_at" not in streaming._sync_live_tools(tuple(streaming.tool_trace))[0]


def test_live_tools_do_not_recover_a_suppressed_result_preview(tmp_path: Path) -> None:
    """Job handle recovery must not disclose a full result that the public trace suppresses."""
    config = _config(tmp_path)
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(_ROOM_ID, None, "$question"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **_records().hooks(),
    )
    entry = ToolTraceEntry(
        type="tool_call_completed",
        tool_name="call_tool",
        args_preview="name=sha…",
        result_preview="{…",
        truncated=True,
        call=ReportedCall(
            tool_call_id="c1",
            tool_name="call_tool",
            tool_args={"name": "sharing_read"},
            result='{"job_id":"fixture-id","tool":"example","status":"running"}',
        ),
    )
    assert "result_preview" not in streaming._sync_live_tools((entry,))[0]


def test_sync_live_tools_guards_reused_call_id_progress_to_running_entry(tmp_path: Path) -> None:
    """A running call's progress never attaches to an earlier completed trace row with the same call ID."""
    config = _config(tmp_path)
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(_ROOM_ID, None, "$question"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **_records().hooks(),
    )
    streaming._presentation.append_tool_trace(
        ToolTraceEntry(type="tool_call_completed", tool_name="bash", tool_call_id="c1", result_preview="ok"),
    )
    streaming._presentation.append_tool_trace(
        ToolTraceEntry(type="tool_call_started", tool_name="bash", tool_call_id="c1", started_at=1002.5),
    )
    streaming.apply_chunk(ToolProgress("c1", "step 2"))

    completed_row, running_row = streaming._sync_live_tools(tuple(streaming.tool_trace))
    assert "progress" not in completed_row
    assert "started_at" not in completed_row
    assert running_row["progress"] == "step 2"
    assert running_row["started_at"] == 1002.5


@pytest.mark.asyncio
async def test_structured_started_at_update_reaches_live_frames_without_durable_edit(
    tmp_path: Path,
    frames: _Frames,
) -> None:
    """Adding `started_at` to a tracked running entry updates live frames without triggering a durable edit."""
    config = _config(tmp_path)
    streaming = _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(_ROOM_ID, None, "$question"),
        config=config,
        runtime_paths=runtime_paths_for(config),
        show_tool_calls=True,
        **_records().hooks(),
    )
    initial = ToolTraceEntry(type="tool_call_started", tool_name="bash", tool_call_id="c1", started_at=None)
    streaming._presentation.apply_tool_trace_snapshot([initial])
    prepared = await streaming._prepare_delivery_async(allow_empty_progress=True)
    assert prepared is not None
    streaming._mark_delivery_committed(prepared)
    assert not streaming.has_uncommitted_presentation()

    progress_version = streaming._tool_progress_version
    with_start = ToolTraceEntry(type="tool_call_started", tool_name="bash", tool_call_id="c1", started_at=1001.25)
    streaming._presentation.apply_tool_trace_snapshot([with_start])
    assert streaming.tool_trace[0] is not with_start
    assert streaming.tool_trace[0].started_at == 1001.25
    assert streaming._tool_progress_version > progress_version
    assert not streaming.has_uncommitted_presentation()
    assert streaming._sync_live_tools(tuple(streaming.tool_trace))[0]["started_at"] == 1001.25

    edits = _Edits()
    records = FakeReplyRecords()
    body = "Working\n\n🔧 `bash` [1] ⏳"
    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=edits.edit)):
        async with stream_progress_edits(
            make_matrix_client_mock(user_id="@mindroom_code:localhost"),
            MessageTarget.resolve(_ROOM_ID, None, "$question"),
            config,
            runtime_paths_for(config),
            provenance=UNRESTRICTED_OUTPUT,
            event_id="$answer",
            show_tool_calls=True,
            **records.progress_hooks(),
        ) as publish:
            await publish(StructuredStreamChunk(content=body, tool_trace=[initial]))
            await asyncio.sleep(0.1)
            await publish(StructuredStreamChunk(content=body, tool_trace=[with_start]))
            await asyncio.sleep(0.1)

    assert len(edits.contents) == 1
    assert [write.kind for write in records.writes] == ["progress", "progress_delivered"]
    entries = [state[0] for state in _tool_states(frames.sent) if state]
    assert any(entry.get("started_at") == 1001.25 for entry in entries)
