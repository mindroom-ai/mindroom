"""Pure unit tests for the OpenAI streaming wire-format protocol.

Covers chunk formatting for text deltas, tool-call deltas, finish reasons,
and SSE line framing without any agent setup.
"""

from __future__ import annotations

import json
import time

from mindroom.api.openai_streaming_protocol import (
    SSE_DONE,
    CompletionStreamState,
    ToolStreamState,
    extract_stream_text,
    finalize_pending_tools,
    format_stream_tool_event,
    new_completion_id,
    sse_chunk,
)
from mindroom.constants import ToolTracePreviewLimits
from mindroom.llm.events import RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.tool_system.events import FailedReply


def _parse_sse_line(line: str) -> dict:
    assert line.startswith("data: ")
    assert line.endswith("\n\n")
    return json.loads(line.removeprefix("data: ").strip())


class TestCompletionStreamState:
    """Tests for CompletionStreamState.begin()."""

    def test_begin_allocates_openai_style_identity(self) -> None:
        """begin() produces a chatcmpl id, current timestamp, and fresh tool state."""
        before = int(time.time())
        state = CompletionStreamState.begin("general")
        after = int(time.time())

        assert state.completion_id.startswith("chatcmpl-")
        assert before <= state.created <= after
        assert state.model == "general"
        assert state.tool_state.next_tool_id == 1
        assert state.tool_state.tool_ids_by_call_id == {}

    def test_new_completion_ids_are_unique(self) -> None:
        """Each completion ID is unique."""
        assert new_completion_id() != new_completion_id()
        assert new_completion_id().startswith("chatcmpl-")


class TestSSEFraming:
    """Tests for SSE chunk assembly and line framing."""

    def test_text_delta_chunk(self) -> None:
        """A content delta is framed as one data: line with the chunk schema."""
        state = CompletionStreamState(completion_id="chatcmpl-abc", created=123, model="general")
        line = sse_chunk(state, {"content": "Hello"})

        chunk = _parse_sse_line(line)
        assert chunk["id"] == "chatcmpl-abc"
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["created"] == 123
        assert chunk["model"] == "general"
        assert chunk["choices"] == [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]

    def test_role_announcement_chunk(self) -> None:
        """The initial role announcement carries only the assistant role."""
        state = CompletionStreamState(completion_id="chatcmpl-abc", created=123, model="general")
        chunk = _parse_sse_line(sse_chunk(state, {"role": "assistant"}))
        assert chunk["choices"][0]["delta"] == {"role": "assistant"}

    def test_finish_reason_chunk(self) -> None:
        """The terminal chunk has an empty delta and finish_reason stop."""
        state = CompletionStreamState(completion_id="chatcmpl-abc", created=123, model="general")
        chunk = _parse_sse_line(sse_chunk(state, {}, finish_reason="stop"))
        assert chunk["choices"][0]["delta"] == {}
        assert chunk["choices"][0]["finish_reason"] == "stop"

    def test_done_terminator(self) -> None:
        """The stream terminator is the literal OpenAI [DONE] frame."""
        assert SSE_DONE == "data: [DONE]\n\n"


class TestToolCallDeltas:
    """Tests for tool-call trace encoding with stable per-stream IDs."""

    def test_started_and_completed_share_one_tool_id(self) -> None:
        """A started/completed pair for the same call ID reuses the same tool ID."""
        tool_state = ToolStreamState()
        started = ToolExecution(tool_name="search", tool_args={"query": "X"}, tool_call_id="tc-1")
        completed = ToolExecution(tool_name="search", tool_args={"query": "X"}, tool_call_id="tc-1", result="3 results")

        start_text = format_stream_tool_event(ToolStarted(started.call), tool_state)
        done_text = format_stream_tool_event(ToolCompleted(completed.call), tool_state)

        assert start_text == '<tool id="1" state="start">search(query=X)</tool>'
        assert done_text == '<tool id="1" state="done">search(query=X)\n3 results</tool>'
        assert tool_state.tool_ids_by_call_id == {}

    def test_tool_trace_uses_the_stream_s_preview_limits(self) -> None:
        """Both inline tags reflect the limits captured at the start of the completion."""
        state = CompletionStreamState.begin(
            "general",
            preview_limits=ToolTracePreviewLimits(max_args_chars=6, max_result_chars=1),
        )
        tool = ToolExecution(tool_name="search", tool_args={"q": "abcdefgh"}, tool_call_id="tc-1", result="ok")

        assert format_stream_tool_event(ToolStarted(tool.call), state.tool_state) == (
            '<tool id="1" state="start">search(q=abc…)</tool>'
        )
        assert format_stream_tool_event(ToolCompleted(tool.call), state.tool_state) == (
            '<tool id="1" state="done">search(q=abc…)\n…</tool>'
        )

    def test_parallel_tools_get_distinct_ids(self) -> None:
        """Distinct call IDs allocate increasing tool IDs."""
        tool_state = ToolStreamState()
        first = ToolExecution(tool_name="search", tool_args={}, tool_call_id="tc-1")
        second = ToolExecution(tool_name="fetch", tool_args={}, tool_call_id="tc-2")

        first_text = format_stream_tool_event(ToolStarted(first.call), tool_state)
        second_text = format_stream_tool_event(ToolStarted(second.call), tool_state)

        assert '<tool id="1" state="start">' in first_text
        assert '<tool id="2" state="start">' in second_text

    def test_qualified_retired_call_omits_public_previews(self) -> None:
        """A qualified deferred call can have internal previews but does not render them in deltas."""
        tool_state = ToolStreamState()
        call = ToolExecution(
            tool_call_id="tc-1",
            tool_name="call_tool",
            tool_args={"name": "sharing.sharing_read", "arguments": {"item_id": "fixture-input"}},
            result="fixture-output",
        ).call
        started = format_stream_tool_event(ToolStarted(call), tool_state)
        completed = format_stream_tool_event(ToolCompleted(call), tool_state)
        assert started == '<tool id="1" state="start">call_tool()</tool>'
        assert completed == '<tool id="1" state="done">call_tool()\n</tool>'

    def test_known_deferred_target_keeps_diagnostic_when_preview_name_is_clipped(self) -> None:
        """A known nonprivate target wins over a preview that could name a retired tool."""
        tool_state = ToolStreamState(preview_limits=ToolTracePreviewLimits(max_args_chars=8))
        call = ToolExecution(
            tool_call_id="tc-1",
            tool_name="call_tool",
            tool_args={"name": "shared_directories_read", "arguments": 42},
            result="Pass a JSON object",
            is_error=True,
        ).call
        assert format_stream_tool_event(ToolStarted(call), tool_state) == (
            '<tool id="1" state="start">call_tool(name=sh…)</tool>'
        )
        assert format_stream_tool_event(ToolCompleted(call), tool_state) == (
            '<tool id="1" state="done">call_tool(name=sh…)\nPass a JSON object</tool>'
        )

    def test_matching_call_ids_in_different_runs_stay_independent(self) -> None:
        """Completing one run's call leaves the other run's matching call pending."""
        tool_state = ToolStreamState()
        call = ToolExecution(tool_name="search", tool_args={}, tool_call_id="call_1", result="ok").call

        assert format_stream_tool_event(ToolStarted(call), tool_state, run_scope="first") == (
            '<tool id="1" state="start">search()</tool>'
        )
        assert format_stream_tool_event(ToolStarted(call), tool_state, run_scope="second") == (
            '<tool id="2" state="start">search()</tool>'
        )
        assert format_stream_tool_event(ToolCompleted(call), tool_state, run_scope="second") == (
            '<tool id="2" state="done">search()\nok</tool>'
        )
        assert finalize_pending_tools(tool_state) == '<tool id="1" state="done">(interrupted)</tool>'

    def test_completed_without_start_allocates_new_id(self) -> None:
        """A completion that was never announced still gets a usable tool ID."""
        tool_state = ToolStreamState()
        completed = ToolExecution(tool_name="search", tool_args={}, tool_call_id="tc-9", result="ok")
        text = format_stream_tool_event(ToolCompleted(completed.call), tool_state)
        assert '<tool id="1" state="done">' in text

    def test_tool_payload_is_escaped(self) -> None:
        """Tool names, args, and results are XML-escaped in the inline trace."""
        tool_state = ToolStreamState()
        completed = ToolExecution(
            tool_name="search",
            tool_args={"query": "</tool><b>pwn</b>"},
            tool_call_id="tc-1",
            result="</tool><i>boom</i>",
        )
        text = format_stream_tool_event(ToolCompleted(completed.call), tool_state)
        assert "</tool><b>pwn</b>" not in text
        assert "&lt;/tool&gt;&lt;b&gt;pwn&lt;/b&gt;" in text
        assert "&lt;/tool&gt;&lt;i&gt;boom&lt;/i&gt;" in text

    def test_finalize_pending_tools_closes_interrupted_calls(self) -> None:
        """Started-but-never-completed calls are closed with an interrupted done tag."""
        tool_state = ToolStreamState()
        started = ToolExecution(tool_name="search", tool_args={}, tool_call_id="tc-1")
        format_stream_tool_event(ToolStarted(started.call), tool_state)

        pending = finalize_pending_tools(tool_state)
        assert pending == '<tool id="1" state="done">(interrupted)</tool>'
        assert tool_state.tool_ids_by_call_id == {}
        assert finalize_pending_tools(tool_state) is None


class TestStreamTextExtraction:
    """Tests for extracting wire text from core stream chunk events."""

    def test_content_event_text(self) -> None:
        """A reply text delta streams through as text."""
        assert extract_stream_text(TextDelta("Hello"), ToolStreamState()) == "Hello"

    def test_a_failed_reply_streams_its_text(self) -> None:
        """A failed turn's reply streams through as its text."""
        reply = FailedReply("⚠️ Error: boom", RuntimeError("boom"))
        assert extract_stream_text(reply, ToolStreamState()) == "⚠️ Error: boom"

    def test_tool_event_becomes_tool_trace(self) -> None:
        """Tool events are encoded as inline tool traces."""
        started = ToolExecution(tool_name="search", tool_args={}, tool_call_id="tc-1")
        text = extract_stream_text(ToolStarted(started.call), ToolStreamState())
        assert text == '<tool id="1" state="start">search()</tool>'

    def test_finished_run_yields_nothing(self) -> None:
        """The finished run is not a text delta."""
        assert extract_stream_text(RunFinished(RunRecord(run_id="run", content="final")), ToolStreamState()) is None
