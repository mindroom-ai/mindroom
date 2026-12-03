"""Tests for the thread summary tool."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

import mindroom.tools  # noqa: F401
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.thread_summary import ThreadSummaryTools
from mindroom.matrix.provenance import TurnOutput
from mindroom.message_target import MessageTarget
from mindroom.thread_summary.notices import ThreadSummaryWriteError, _ThreadSummaryWriteResult
from mindroom.thread_summary.state import THREAD_SUMMARY_MAX_LENGTH
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.turn_restrictions import SLACK_WRITE_CAPABILITY, TurnRestrictions
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.conftest import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)


def _make_context(
    *,
    room_id: str = "!room:localhost",
    thread_id: str | None = "$thread:localhost",
    reply_to_event_id: str | None = None,
) -> ToolRuntimeContext:
    runtime_root = Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(runtime_root),
    )
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=reply_to_event_id,
        ),
        requester_id="@user:localhost",
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
        storage_path=None,
    )


def _write_result(
    *,
    event_id: str = "$summary-event:localhost",
    message_count: int = 3,
    summary: str = "done",
) -> _ThreadSummaryWriteResult:
    return _ThreadSummaryWriteResult(
        event_id=event_id,
        message_count=message_count,
        summary=summary,
    )


def test_thread_summary_tool_registered_and_instantiates() -> None:
    """Thread summary should be available from the metadata registry."""
    runtime_root = Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(runtime_root),
    )

    assert "thread_summary" in builtin_tool_registry()
    assert isinstance(
        get_tool_by_name(
            "thread_summary",
            runtime_paths_for(config),
            worker_target=None,
            tools=builtin_tool_registry(),
        ),
        ThreadSummaryTools,
    )


@pytest.mark.asyncio
async def test_thread_summary_tool_requires_runtime_context() -> None:
    """Tool calls should fail clearly outside Matrix runtime context."""
    payload = json.loads(await ThreadSummaryTools().set_thread_summary("summary"))

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_summary"
    assert payload["action"] == "set"
    assert "context" in payload["message"]


@pytest.mark.asyncio
async def test_set_thread_summary_defaults_to_context_room_and_thread() -> None:
    """The tool uses the current room, resolved thread, and turn restrictions."""
    tool = ThreadSummaryTools()
    restrictions = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    context = replace(_make_context(thread_id="$ctx-thread:localhost"), turn_restrictions=restrictions)

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_summary.set_manual_thread_summary",
            new=AsyncMock(
                return_value=_write_result(
                    summary="🧵 Ready for review",
                ),
            ),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("  🧵 Ready\nfor\t review  "))

    assert payload == {
        "action": "set",
        "event_id": "$summary-event:localhost",
        "message_count": 3,
        "pinned": True,
        "room_id": "!room:localhost",
        "status": "ok",
        "summary": "🧵 Ready for review",
        "thread_id": "$ctx-thread:localhost",
        "tool": "thread_summary",
    }
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$ctx-thread:localhost",
        allow_standalone_root=False,
    )
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "  🧵 Ready\nfor\t review  ",
        config=context.config,
        runtime_paths=context.runtime_paths,
        conversation_reader=context.conversation_reader,
        entity_name=context.agent_name,
        membership_index=context.require_agent_reply_memberships(),
        pin=True,
        provenance=TurnOutput(context.turn_restrictions),
    )


@pytest.mark.asyncio
async def test_set_thread_summary_returns_helper_summary() -> None:
    """The tool should return the normalized summary produced by the shared write helper."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_summary.set_manual_thread_summary",
            new=AsyncMock(return_value=_write_result(summary="Fix ISSUE-116")),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("# **Fix** [ISSUE-116](http://example.com)"))

    assert payload["status"] == "ok"
    assert payload["summary"] == "Fix ISSUE-116"
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$ctx-thread:localhost",
        "# **Fix** [ISSUE-116](http://example.com)",
        config=context.config,
        runtime_paths=context.runtime_paths,
        conversation_reader=context.conversation_reader,
        entity_name=context.agent_name,
        membership_index=context.require_agent_reply_memberships(),
        pin=True,
        provenance=TurnOutput(context.turn_restrictions),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room_id", "message"),
    [
        ("   ", "room_id must be a non-empty string."),
        ("Ops Room", "Unknown room 'Ops Room'; pass a room ID, alias, or configured room name."),
    ],
)
async def test_set_thread_summary_rejects_blank_or_unknown_room_id(room_id: str, message: str) -> None:
    """A blank room ID does not fall back to the context room, and an unknown room name is not an access denial."""
    tool = ThreadSummaryTools()
    context = _make_context()

    with tool_runtime_context(context):
        payload = json.loads(await tool.set_thread_summary("done", room_id=room_id))

    assert payload["status"] == "error"
    assert payload["room_id"] == room_id
    assert payload["message"] == message


@pytest.mark.asyncio
async def test_set_thread_summary_normalizes_explicit_thread_id() -> None:
    """Explicit event IDs should be normalized to the canonical thread root."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id=None)

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$thread-root:localhost"),
        ) as mock_normalize,
        patch(
            "mindroom.custom_tools.thread_summary.set_manual_thread_summary",
            new=AsyncMock(return_value=_write_result(message_count=4)),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("done", thread_id="$reply-event:localhost"))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$thread-root:localhost"
    mock_normalize.assert_awaited_once_with(
        context.conversation_reader,
        context.relations,
        context.room_id,
        "$reply-event:localhost",
        allow_standalone_root=False,
    )
    mock_set.assert_awaited_once_with(
        context.client,
        context.room_id,
        "$thread-root:localhost",
        "done",
        config=context.config,
        runtime_paths=context.runtime_paths,
        conversation_reader=context.conversation_reader,
        entity_name=context.agent_name,
        membership_index=context.require_agent_reply_memberships(),
        pin=True,
        provenance=TurnOutput(context.turn_restrictions),
    )


@pytest.mark.asyncio
async def test_set_thread_summary_requires_explicit_thread_context_for_room_reply() -> None:
    """Room-level replies should not invent a thread target from plain reply context."""
    tool = ThreadSummaryTools()
    context = _make_context(
        thread_id=None,
        reply_to_event_id="$root-event:localhost",
    )

    with tool_runtime_context(context):
        payload = json.loads(await tool.set_thread_summary("done"))

    assert payload["status"] == "error"
    assert payload["thread_id"] is None
    assert "thread_id is required" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_set_thread_summary_cross_room_requires_authorization() -> None:
    """Explicit room targeting should enforce the same room access checks as other Matrix tools."""
    tool = ThreadSummaryTools()
    context = _make_context()

    with tool_runtime_context(context):
        payload = json.loads(await tool.set_thread_summary("done", room_id="!other:localhost"))

    assert payload["status"] == "error"
    assert payload["action"] == "set"
    assert payload["room_id"] == "!other:localhost"
    assert "Not authorized" in payload["message"]


@pytest.mark.asyncio
async def test_set_thread_summary_cross_room_does_not_inherit_context_thread() -> None:
    """Cross-room writes should not silently reuse the origin room thread context."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id="$origin-thread:localhost")

    with (
        patch("mindroom.custom_tools.thread_summary.room_access_allowed", return_value=True),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("done", room_id="!other:localhost"))

    assert payload["status"] == "error"
    assert payload["action"] == "set"
    assert payload["room_id"] == "!other:localhost"
    assert "thread_id is required" in payload["message"]


@pytest.mark.asyncio
async def test_set_thread_summary_rejects_blank_summary() -> None:
    """Blank summaries should be rejected before any Matrix work starts."""
    tool = ThreadSummaryTools()
    context = _make_context()

    with tool_runtime_context(context):
        payload = json.loads(await tool.set_thread_summary("   "))

    assert payload["status"] == "error"
    assert payload["action"] == "set"
    assert payload["room_id"] == context.room_id
    assert "summary must be a non-empty string" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [{"summary": 123}, {"summary": "done", "room_id": 123}, {"summary": "done", "thread_id": ["$t"]}],
)
async def test_set_thread_summary_rejects_malformed_arguments(arguments: dict[str, object]) -> None:
    """Arguments that disagree with the signature fail call validation before the tool body runs."""
    entrypoint = toolkit_offers(ThreadSummaryTools(), "set_thread_summary").entrypoint
    context = _make_context()

    with tool_runtime_context(context), pytest.raises(ValidationError):
        await entrypoint(**arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("summary", "error"),
    [
        (
            "x" * (THREAD_SUMMARY_MAX_LENGTH + 1),
            f"summary must be {THREAD_SUMMARY_MAX_LENGTH} characters or fewer after whitespace normalization.",
        ),
        ("done", "Failed to fetch thread history for the target thread."),
        ("failed write", "Failed to send thread summary event."),
    ],
    ids=["overlong", "fetch-failure", "send-failure"],
)
async def test_set_thread_summary_returns_helper_write_error(summary: str, error: str) -> None:
    """Validation, fetch, and send failures of the shared write helper pass through as the error payload."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_summary.set_manual_thread_summary",
            new=AsyncMock(side_effect=ThreadSummaryWriteError(error)),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary(summary))

    assert payload["status"] == "error"
    assert payload["room_id"] == context.room_id
    assert payload["thread_id"] == "$ctx-thread:localhost"
    assert payload["message"] == error


@pytest.mark.asyncio
async def test_set_thread_summary_returns_error_when_normalize_raises() -> None:
    """Normalization exceptions should return the standard error payload."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id=None)

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(side_effect=TimeoutError("timed out")),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("done", thread_id="$reply-event:localhost"))

    assert payload["status"] == "error"
    assert payload["thread_id"] == "$reply-event:localhost"
    assert payload["message"] == "Failed to resolve a canonical thread root for the target event."


@pytest.mark.asyncio
async def test_set_thread_summary_forwards_pin_false() -> None:
    """pin=False writes a summary and releases the thread for automatic summaries."""
    tool = ThreadSummaryTools()
    context = _make_context(thread_id="$ctx-thread:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(return_value="$ctx-thread:localhost"),
        ),
        patch(
            "mindroom.custom_tools.thread_summary.set_manual_thread_summary",
            new=AsyncMock(return_value=_write_result(summary="A routine title")),
        ) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.set_thread_summary("A routine title", pin=False))

    assert payload["status"] == "ok"
    assert payload["pinned"] is False
    assert mock_set.await_args.kwargs["pin"] is False
