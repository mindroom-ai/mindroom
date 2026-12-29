"""Focused tests for explicit response source ownership."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindroom.llm.runs import RunRequirement, ToolExecution
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import PausedAttempt
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.test_response_runner_focused import _admit_approval_source, _in_reply_span, _ordered_pause

if TYPE_CHECKING:
    from pathlib import Path


def test_response_source_values_are_validated_and_immutable() -> None:
    """Malformed or mutable ownership identities cannot cross the response seam."""
    response_sources = ResponseSources(
        pending_event_ids=("$revision",),
        logical_source_event_ids=("$source",),
        discovery_event_ids=("$alias",),
    )
    with pytest.raises(FrozenInstanceError):
        response_sources.pending_event_ids = ("$other",)
    with pytest.raises(ValueError, match="pending_event_ids must not be empty"):
        ResponseSources(pending_event_ids=(), logical_source_event_ids=("$source",))
    with pytest.raises(ValueError, match="logical_source_event_ids must not be empty"):
        ResponseSources(pending_event_ids=("$revision",), logical_source_event_ids=())
    with pytest.raises(ValueError, match="duplicate"):
        ResponseSources(
            pending_event_ids=("$revision", "$revision"),
            logical_source_event_ids=("$source",),
        )


def test_a_turn_names_its_reply_rows_by_all_its_messages_in_a_short_name() -> None:
    """A one-message turn's rows keep its message's name; a coalesced turn's name differs from each of its messages'."""
    single = ResponseSources(("$newest",), ("$newest",))
    pair = ResponseSources(("$newest", "$older"), ("$older", "$newest"))
    other_pair = ResponseSources(("$newest", "$other"), ("$other", "$newest"))
    many = tuple(f"${index:043d}" for index in range(500))
    flood = ResponseSources(many, many)

    assert single.delivery_id == "$newest"
    assert pair.delivery_id.startswith("$newest+")
    assert len({single.delivery_id, pair.delivery_id, other_pair.delivery_id}) == 3
    # The outbox keys rows by this name, so it stays short however many messages coalesced.
    assert len(flood.delivery_id) < 100


@pytest.mark.asyncio
async def test_explicit_edit_sources_ignore_unrelated_model_metadata(tmp_path: Path) -> None:
    """Approval suspension persists only the pending edit selected by the producer."""
    runner = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner)
    principal = runner.deps.replies.store
    await _admit_approval_source(principal, event_id="$edit")
    await _admit_approval_source(principal, event_id="$settled")
    await principal.settle_many(("$settled",))
    request = replace(
        _plain_request(_target(thread_id="$thread"), source_event_id="$edit"),
        sources=ResponseSources(
            pending_event_ids=("$edit",),
            logical_source_event_ids=("$source",),
        ),
        edit_regeneration=True,
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: ["$settled"]},
        # A regeneration replaces the answer it names.
        existing_event_id="$answer",
    )
    paused = _ordered_pause(
        PausedAttempt(
            session_id="session-1",
            run_id="run-paused",
            requirements=(
                RunRequirement(
                    ToolExecution(tool_call_id="call-1", tool_name="read_document", requires_confirmation=True),
                ),
            ),
            toolkit_owners={("general", "read_document"): "test_toolkit"},
        ),
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@user:localhost",
        room_id=request.room_id,
        thread_id=request.thread_id,
        resolved_thread_id=request.response_envelope.target.resolved_thread_id,
        session_id=paused.session_id,
    )

    with (
        patch("mindroom.approval.continuation_runner.uuid4", return_value=MagicMock(hex="approval-explicit-edit")),
        patch("mindroom.approval.response.resolve_tool_approval_approver", return_value="@user:localhost"),
        patch("mindroom.approval.response.evaluate_tool_approval", new=AsyncMock(return_value=(True, 60.0))),
    ):
        async with _in_reply_span(runner, request, placeholder_event_id=None):
            await runner.approvals.suspend_for_approval(
                paused,
                request=request,
                target=request.response_envelope.target,
                execution_identity=identity,
                entity_kind="agent",
                history_scope=runner.deps.state_writer.history_scope(),
                show_tool_calls=True,
            )

    continuation = await principal.approvals.approval_continuation("approval-explicit-edit")
    assert continuation is not None
    assert continuation.source_event_ids == ("$edit",)
    assert continuation.sources == request.sources
    resumed = runner.approvals.approval_response_request(
        continuation,
        target=request.response_envelope.target,
    )
    assert resumed.sources == request.sources
    assert await principal.approvals.approval_continuation_for_source("$settled") is None
    assert await principal.is_pending("$edit")
    assert not await principal.is_pending("$settled")
