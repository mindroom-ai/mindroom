"""Regression tests for the streaming terminal transport boundary."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import nio
import pytest

from mindroom import interactive
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.delivery_gateway import (
    DeliveryGateway,
    DeliveryGatewayDeps,
    FinalDeliveryRequest,
    ResponseIdentity,
)
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.final_delivery import Completed, Failed, FailureCause, Owed, Suppressed, Suppression
from mindroom.hooks.context import MessageEnvelope
from mindroom.llm.events import RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, MatrixDeliveryFailure, MatrixDeliveryFailureKind
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.memory.contracts import MemoryExposure
from mindroom.message_target import MessageTarget
from mindroom.post_response_effects import (
    PostResponseEffectsSupport,
    ResponseOutcome,
    apply_post_response_effects,
)
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import Segment
from mindroom.response_sources import ResponseSources
from mindroom.streaming import StreamCompletion, TerminalStreamAnswer, send_streaming_response
from tests.reply_span_helpers import reply_span
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.streaming_helpers import FakeReplyRecords
from tests.support.delivery import make_membership_stub
from tests.support.outbox import ignore_final_delivery_handoff, make_outbox_mock
from tests.support.turn_inputs import message_origin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.event_journal.views import MatrixDeliveryView
    from mindroom.reply_scope import SpanHandle


def _config(tmp_path: Path) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(
            agents={"code": AgentConfig(display_name="Code", rooms=["!room:localhost"])},
            teams={},
            room_models={},
            models={"default": ModelConfig(provider="ollama", id="test-model")},
            router=RouterConfig(model="default"),
        ),
        runtime_paths,
    )


def _client() -> AsyncMock:
    client = make_matrix_client_mock(user_id="@mindroom_code:localhost")
    client.room_get_event_relations = Mock(return_value=_empty_async_iter())
    return client


def _room_send_response(event_id: str) -> MagicMock:
    response = MagicMock()
    response.__class__ = nio.RoomSendResponse
    response.event_id = event_id
    return response


async def _empty_async_iter() -> AsyncIterator[None]:
    if False:
        yield None


async def _empty_stream() -> AsyncIterator[str]:
    if False:
        yield ""


def _envelope() -> MessageEnvelope:
    return MessageEnvelope(
        source_event_id="$reply",
        target=MessageTarget.resolve("!room:localhost", None, "$reply"),
        body="hello",
        attachment_ids=(),
        mentioned_agents=(),
        agent_name="code",
        origin=message_origin(
            sender_id="@user:localhost",
            requester_id="@user:localhost",
            source_kind=MESSAGE_SOURCE_KIND,
        ),
    )


def _reply_span(
    principal: PrincipalStore,
    *,
    thread_id: str | None = None,
    placeholder_event_id: str | None = None,
) -> AbstractAsyncContextManager[SpanHandle]:
    """Run delivery in the reply span of the test envelope's source."""
    return reply_span(
        principal,
        source_event_id=_envelope().source_event_id,
        room_id="!room:localhost",
        thread_id=thread_id,
        entity_name="code",
        placeholder_event_id=placeholder_event_id,
    )


def _delivery_gateway(
    tmp_path: Path,
    outbox: MatrixDeliveryView | None = None,
    *,
    client: AsyncMock | None = None,
) -> DeliveryGateway:
    config = _config(tmp_path)
    response_hooks = SimpleNamespace(
        apply_final_response_transform=AsyncMock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)),
        apply_before_response=AsyncMock(
            return_value=SimpleNamespace(
                response_text="final answer",
                response_kind="ai",
                tool_trace=None,
                extra_content=None,
                envelope=_envelope(),
                suppress=False,
            ),
        ),
    )
    return DeliveryGateway(
        DeliveryGatewayDeps(
            runtime=SimpleNamespace(
                client=client if client is not None else _client(),
                orchestrator=None,
                config=config,
                runtime_started_at=0.0,
            ),
            runtime_paths=runtime_paths_for(config),
            agent_name="code",
            logger=Mock(),
            resolver=SimpleNamespace(deps=SimpleNamespace(conversation_reader=make_conversation_reader_mock())),
            response_hooks=response_hooks,
            outbox=outbox or make_outbox_mock(),
            turn_handoff=ignore_final_delivery_handoff,
        ),
    )


@pytest.mark.asyncio
async def test_empty_stream_keeps_placeholder_for_span_exit(tmp_path: Path) -> None:
    """Draining an empty stream reports the adopted placeholder without writing a terminal update."""
    config = _config(tmp_path)
    client = _client()

    with patch("mindroom.streaming.edit_message_result", new=AsyncMock()) as edit:
        outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=client,
            target=MessageTarget.resolve("!room:localhost", None, "$reply", room_mode=True),
            config=config,
            runtime_paths=runtime_paths_for(config),
            response_stream=_empty_stream(),
            existing_event_id="$thinking",
            adopt_existing_placeholder=True,
            **FakeReplyRecords().hooks(),
        )

    assert outcome.event_id == "$thinking"
    assert outcome.span.text == ""
    assert outcome.acknowledged_body == "Thinking..."
    assert outcome.acknowledged_visible_state == "placeholder_only"
    edit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_event_id", [None, "$placeholder"], ids=["create", "edit"])
async def test_streamed_final_stays_owed_until_recovery(
    tmp_path: Path,
    journal_store: EventJournalStore,
    existing_event_id: str | None,
) -> None:
    """One foreground send attempts the frozen FINAL; only recovery resends it."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    gateway = replace(gateway, deps=replace(gateway.deps, sending_device_id=lambda: "DEVICE"))
    durable_edit = AsyncMock(
        return_value=MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "homeserver hiccup"),
    )
    failure_edit = AsyncMock(return_value=None)
    with (
        patch("mindroom.delivery_gateway.send_frozen_outcome", new=durable_edit),
        patch("mindroom.delivery_gateway.edit_message_outcome", new=failure_edit),
    ):
        async with _reply_span(principal, placeholder_event_id=existing_event_id):
            outcome = await gateway.deliver_final(
                FinalDeliveryRequest(
                    target=MessageTarget.resolve("!room:localhost", None, "$reply"),
                    existing_event_id=existing_event_id,
                    stream_completion=StreamCompletion(
                        span=Segment(kind="answer", text="final answer "),
                        event_id=existing_event_id,
                    ),
                    identity=ResponseIdentity(
                        response_kind="ai",
                        response_envelope=_envelope(),
                        correlation_id="corr-refused-final-edit",
                        turn_id="turn-1",
                        sources=ResponseSources((_envelope().source_event_id,), (_envelope().source_event_id,)),
                    ),
                    tool_trace=None,
                    extra_content=None,
                ),
            )

    assert durable_edit.await_count == 1
    failure_edit.assert_not_awaited()
    assert outcome.ending == Owed()
    assert outcome.final_visible_event_id is None
    owed = await gateway.deps.outbox.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL)
    assert owed is not None
    assert owed.attempted
    assert not owed.retired
    assert not owed.permanently_failed
    assert owed.acknowledged_event_id is None
    assert owed.edits_event_id == existing_event_id
    visible = owed.payload["m.new_content"] if existing_event_id is not None else owed.payload
    assert visible["body"] == "final answer "
    assert visible["io.mindroom.stream_status"] == "completed"
    first_attempt = durable_edit.await_args
    durable_edit.return_value = DeliveredMatrixEvent("$final-edit", content_sent=owed.payload)
    with (
        patch("mindroom.delivery_gateway.send_frozen_outcome", new=durable_edit),
        patch("mindroom.delivery_gateway.edit_message_outcome", new=failure_edit),
    ):
        await gateway._recovery_worker().flush(delivery_id="$reply", stage=DeliveryStage.FINAL)
    assert durable_edit.await_count == 2
    assert durable_edit.await_args.args == first_attempt.args
    assert durable_edit.await_args.kwargs["transaction_id"] == first_attempt.kwargs["transaction_id"]
    failure_edit.assert_not_awaited()
    delivered = await gateway.deps.outbox.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL)
    assert delivered is not None
    assert delivered.acknowledged_event_id == "$final-edit"
    assert delivered.payload == owed.payload
    assert delivered.transaction_id == owed.transaction_id
    gateway.deps.response_hooks.apply_final_response_transform.assert_awaited_once()
    gateway.deps.response_hooks.apply_before_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_transport_final_event_only_body_uses_canonical_final_candidate(tmp_path: Path) -> None:
    """A whitespace-only stream leaves the canonical final candidate intact and pre-visible."""
    config = _config(tmp_path)
    client = _client()

    async def final_only_stream() -> AsyncIterator[object]:
        yield TextDelta(" \n")
        yield RunFinished(RunRecord(run_id="run-final", content=" hello from final event \n"))

    async def record_edit(*_args: object, **_kwargs: object) -> DeliveredMatrixEvent:
        content = _args[3]
        return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(content))

    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
        outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=client,
            target=MessageTarget.resolve("!room:localhost", None, "$reply", room_mode=True),
            config=config,
            runtime_paths=runtime_paths_for(config),
            response_stream=final_only_stream(),
            existing_event_id="$thinking",
            adopt_existing_placeholder=True,
            **FakeReplyRecords().hooks(),
        )

    assert outcome.span.text == ""
    assert outcome.acknowledged_body == "Thinking..."
    assert outcome.acknowledged_visible_state == "placeholder_only"
    assert outcome.answer().text == " hello from final event \n"


@pytest.mark.asyncio
async def test_run_completed_content_does_not_rewrite_visible_stream_text(tmp_path: Path) -> None:
    """Canonical completion content must not replace visible streamed text during streaming."""
    config = _config(tmp_path)
    client = _client()
    captured_edits: list[dict[str, Any]] = []

    async def tool_then_final_content() -> AsyncIterator[object]:
        yield TextDelta("Let me search...\n\n")
        tool = ToolExecution(
            tool_call_id="call-run_shell_command",
            tool_name="run_shell_command",
            tool_args={"cmd": "pwd"},
            result="ok",
        )
        yield ToolStarted(call=tool.call)
        yield ToolCompleted(call=tool.call)
        yield RunFinished(RunRecord(run_id="run-final", content="Final answer"))

    async def record_edit(*_args: object, **_kwargs: object) -> DeliveredMatrixEvent:
        content = _args[3]
        captured_edits.append(content)
        return DeliveredMatrixEvent(event_id="$edit", content_sent=dict(content))

    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_edit)):
        outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=client,
            target=MessageTarget.resolve("!room:localhost", None, "$reply", room_mode=True),
            config=config,
            runtime_paths=runtime_paths_for(config),
            response_stream=tool_then_final_content(),
            existing_event_id="$placeholder",
            adopt_existing_placeholder=True,
            **FakeReplyRecords().hooks(),
        )

    assert outcome.event_id == "$placeholder"
    assert outcome.span.text.startswith("Let me search...")
    assert "🔧 `run_shell_command` [1]" in outcome.span.text
    assert "Final answer" not in outcome.span.text
    assert captured_edits[-1]["body"] == outcome.acknowledged_body


@pytest.mark.asyncio
async def test_streamed_interactive_final_reply_registers_reactions_on_root_event(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A streamed final interactive block should register reactions on the displayed root event."""
    config = _config(tmp_path)
    target = MessageTarget.resolve("!room:localhost", "$thread-root", "$reply")
    client = _client()
    raw_interactive = (
        "```interactive\n"
        "{\n"
        '  "question": "Interactive-question repro test: do the emoji reaction options show up on this message?",\n'
        '  "options": [\n'
        '    {"emoji": "✅", "label": "Yes", "value": "yes"},\n'
        '    {"emoji": "❌", "label": "No", "value": "no"},\n'
        '    {"emoji": "🧪", "label": "Test", "value": "test"}\n'
        "  ]\n"
        "}\n"
        "```"
    )
    formatted_interactive = interactive.parse_and_format_interactive(raw_interactive, extract_mapping=True)
    captured_stream_edits: list[dict[str, Any]] = []

    async def interactive_stream() -> AsyncIterator[str | RunFinished]:
        yield raw_interactive
        # A different final provider body cannot replace streamed text or its question.
        yield RunFinished(RunRecord(run_id="run-final", content="```interactive\n{"))

    async def record_stream_edit(*args: object, **_kwargs: object) -> DeliveredMatrixEvent:
        content = args[3]
        assert isinstance(content, dict)
        captured_stream_edits.append(dict(content))
        return DeliveredMatrixEvent(event_id="$obsolete-edit", content_sent=dict(content))

    with patch("mindroom.streaming.edit_message_result", new=AsyncMock(side_effect=record_stream_edit)):
        stream_outcome = await send_streaming_response(
            provenance=UNRESTRICTED_OUTPUT,
            client=client,
            target=target,
            config=config,
            runtime_paths=runtime_paths_for(config),
            response_stream=interactive_stream(),
            existing_event_id="$displayed-root",
            adopt_existing_placeholder=True,
            **FakeReplyRecords().hooks(),
        )

    assert stream_outcome.event_id == "$displayed-root"
    assert stream_outcome.acknowledged_body == formatted_interactive.formatted_text
    assert stream_outcome.span.text == raw_interactive
    assert all("io.mindroom.interactive" not in content for content in captured_stream_edits)
    assert captured_stream_edits[-1]["body"] == formatted_interactive.formatted_text
    envelope = _envelope()
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal, client=client)
    with patch(
        "mindroom.delivery_gateway.send_frozen_outcome",
        AsyncMock(return_value=DeliveredMatrixEvent("$final", {})),
    ) as send:
        async with _reply_span(principal, thread_id="$thread-root", placeholder_event_id="$displayed-root"):
            final_outcome = await gateway.deliver_final(
                FinalDeliveryRequest(
                    target=target,
                    stream_completion=stream_outcome,
                    identity=ResponseIdentity(
                        response_kind="ai",
                        response_envelope=envelope,
                        correlation_id="corr-streamed-interactive",
                        turn_id="turn-1",
                        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
                    ),
                    tool_trace=None,
                    extra_content=None,
                ),
            )

    assert final_outcome.ending == Completed()
    assert send.await_args.args[2]["m.new_content"]["io.mindroom.interactive"]["source_event_id"] == "$reply"
    assert final_outcome.delivery_kind == "sent"
    assert final_outcome.final_visible_event_id == "$displayed-root"
    assert final_outcome.final_visible_body == formatted_interactive.formatted_text
    assert dict(final_outcome.option_map or {}) == {
        "✅": "yes",
        "1": "yes",
        "❌": "no",
        "2": "no",
        "🧪": "test",
        "3": "test",
    }
    assert final_outcome.options_list == (
        {"emoji": "✅", "label": "Yes", "value": "yes"},
        {"emoji": "❌", "label": "No", "value": "no"},
        {"emoji": "🧪", "label": "Test", "value": "test"},
    )

    client.room_send.side_effect = [
        _room_send_response("$reaction-yes"),
        _room_send_response("$reaction-no"),
        _room_send_response("$reaction-test"),
    ]
    support = PostResponseEffectsSupport(
        runtime=SimpleNamespace(client=client, config=config),
        logger=get_logger("tests.post_response"),
        runtime_paths=runtime_paths_for(config),
        conversation_reader=make_conversation_reader_mock(),
        membership=make_membership_stub(),
        agent_name="agent",
    )
    # A threaded reply also queues its thread's summary check, which this test leaves out.
    with patch("mindroom.post_response_effects.should_queue_thread_summary_check", return_value=False):
        await apply_post_response_effects(
            final_outcome,
            ResponseOutcome(response_target=target),
            support.build_deps(
                room_id=target.room_id,
                membership_turn_id="$turn",
            ),
        )

    reaction_targets = [call.kwargs["content"]["m.relates_to"]["event_id"] for call in client.room_send.await_args_list]
    reaction_keys = [call.kwargs["content"]["m.relates_to"]["key"] for call in client.room_send.await_args_list]
    assert reaction_targets == ["$displayed-root", "$displayed-root", "$displayed-root"]
    assert "$obsolete-edit" not in reaction_targets
    assert reaction_keys == ["✅", "❌", "🧪"]


@pytest.mark.asyncio
async def test_hook_failure_cleanup_propagates_restart_cancellation(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """Cancellation during cleanup of an ordinary hook failure must reach source settlement."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    gateway.deps.response_hooks.apply_before_response.side_effect = RuntimeError("hook failed")
    gateway.deps.runtime.client.room_redact.side_effect = asyncio.CancelledError("sync_restart")

    with pytest.raises(asyncio.CancelledError, match="sync_restart"):
        async with _reply_span(principal, thread_id="$thread", placeholder_event_id="$placeholder"):
            await gateway.deliver_final(
                FinalDeliveryRequest(
                    target=MessageTarget.resolve("!room:localhost", "$thread", "$reply"),
                    existing_event_id="$placeholder",
                    response_text="answer",
                    identity=ResponseIdentity(
                        response_kind="ai",
                        response_envelope=_envelope(),
                        correlation_id="corr-hook-failure-cleanup-cancel",
                        turn_id="turn-1",
                        sources=ResponseSources((_envelope().source_event_id,), (_envelope().source_event_id,)),
                    ),
                    tool_trace=None,
                    extra_content=None,
                ),
            )


@pytest.mark.asyncio
async def test_an_oversized_send_freezes_the_payload_matrix_receives(tmp_path: Path) -> None:
    """The frozen row must be the wire event, not the oversized original.

    The sidecar upload used to happen inside the send, after the row was
    claimed and frozen, so the durable payload kept the whole body while
    Matrix received an MXC reference. They disagreed, and a recovery resend
    would upload again -- minting a new MXC, and new encrypted-file keys,
    under a transaction ID the homeserver had already accepted.
    """
    from mindroom.delivery_gateway import SendTextRequest  # noqa: PLC0415 - a request type only this test builds

    gateway = _delivery_gateway(tmp_path)
    gateway.deps.runtime.client.upload.return_value = (nio.UploadResponse("mxc://localhost/sidecar"), None)

    await gateway._send_content(
        SendTextRequest(
            provenance=SYSTEM_OUTPUT,
            target=MessageTarget.resolve("!room:localhost", None, "$src"),
            response_text="",
            delivery_turn_id="$turn",
        ),
        "!room:localhost",
        {"body": "x" * 100_000, "msgtype": "m.text"},
    )

    rows = gateway.deps.outbox.rows  # type: ignore[attr-defined]
    assert rows, "the send never reached the outbox"
    frozen = next(iter(rows.values())).payload
    # Whether the sidecar upload succeeds or degrades to an inline preview is
    # the homeserver's business; either way the row must hold the *prepared*
    # payload, because that is what goes on the wire and what a resend replays.
    assert len(frozen["body"]) < 100_000, "the row kept the oversized original"


def _stream_request(completion: StreamCompletion) -> FinalDeliveryRequest:
    envelope = _envelope()
    return FinalDeliveryRequest(
        target=MessageTarget.resolve("!room:localhost", None, envelope.source_event_id, room_mode=True),
        stream_completion=completion,
        identity=ResponseIdentity(
            response_kind="ai",
            response_envelope=envelope,
            correlation_id="corr-stream-final",
            turn_id="turn-1",
            sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
        ),
    )


@pytest.mark.asyncio
async def test_final_only_answer_cannot_create_before_participation_is_approved(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """An undecided participant never runs whole-answer hooks or creates a FINAL from fallback text."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    completion = StreamCompletion(span=Segment(kind="answer", text=""), terminal=TerminalStreamAnswer("Answer"))
    request = replace(
        _stream_request(completion),
        allow_new_terminal_message=lambda: False,
    )

    async with _reply_span(principal):
        outcome = await gateway.deliver_final(request)

    assert outcome.ending == Failed(FailureCause.NOTHING_TO_SHOW)
    assert await principal.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL) is None
    gateway.deps.response_hooks.apply_before_response.assert_not_awaited()
    gateway.deps.runtime.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("suppress", [False, True], ids=["fallback", "suppressed"])
async def test_an_explicit_empty_final_candidate_still_reaches_before_response(
    tmp_path: Path,
    journal_store: EventJournalStore,
    suppress: bool,
) -> None:
    """RunFinished with empty text is different from arriving at the end with no candidate at all."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    hooks = gateway.deps.response_hooks
    hooks.apply_before_response.return_value.suppress = suppress
    config = _config(tmp_path)
    client = gateway.deps.runtime.client
    client.room_send.return_value = _room_send_response("$answer")

    async def final_only() -> AsyncIterator[RunFinished]:
        yield RunFinished(RunRecord(run_id="run-empty-final", content=""))

    completion = await send_streaming_response(
        client,
        _envelope().target,
        config,
        runtime_paths_for(config),
        final_only(),
        provenance=UNRESTRICTED_OUTPUT,
        **FakeReplyRecords().hooks(),
    )
    assert completion.answer().text == ""
    async with _reply_span(principal):
        outcome = await gateway.deliver_final(_stream_request(completion))

    hooks.apply_before_response.assert_awaited_once()
    assert hooks.apply_before_response.await_args.kwargs["response_text"] == ""
    hooks.apply_final_response_transform.assert_not_awaited()
    final = await principal.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL)
    if suppress:
        assert outcome.ending == Suppressed(Suppression.HOOK)
        assert final is None
        client.room_send.assert_not_awaited()
    else:
        assert outcome.ending == Completed()
        assert final is not None
        assert final.payload["body"] == "final answer"


@pytest.mark.asyncio
async def test_streamed_final_failure_before_enqueue_reports_only_the_acknowledged_answer(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A candidate prompt that never reaches the outbox is not reported as visible and cannot register reactions."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    prompt = '```interactive\n{"question":"Pick one", "options":[{"emoji":"✅", "label":"Yes", "value":"yes"}]}\n```'
    completion = StreamCompletion(
        span=Segment(kind="answer", text=prompt),
        event_id="$existing",
        acknowledged_body="Analyzing results.",
        acknowledged_visible_state="visible_body",
    )
    refused = MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "cannot prepare Matrix event")
    with patch.object(DeliveryGateway, "_capture_reply_row", AsyncMock(return_value=refused)) as capture:
        async with _reply_span(principal, placeholder_event_id="$existing"):
            outcome = await gateway.deliver_final(_stream_request(completion))

    capture.assert_awaited_once()
    assert "io.mindroom.interactive" in capture.await_args.args[2]
    assert outcome.ending == Failed(FailureCause.DELIVERY_FAILED)
    assert outcome.final_visible_event_id == "$existing"
    assert outcome.final_visible_body == "Analyzing results."
    assert outcome.interactive_metadata is None
    assert "io.mindroom.interactive" not in (outcome.extra_content or {})
    assert await principal.load_matrix_delivery(delivery_id="$reply", stage=DeliveryStage.FINAL) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("transform_error", [False, True], ids=["blank", "failed"])
async def test_a_blank_or_failing_final_transform_preserves_the_streamed_body(
    tmp_path: Path,
    journal_store: EventJournalStore,
    transform_error: bool,
) -> None:
    """Only a successful nonblank transform may replace the answer, and FINAL warns about an unclosed prompt."""
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal)
    transform = gateway.deps.response_hooks.apply_final_response_transform
    transform.side_effect = RuntimeError("transform failed") if transform_error else None
    transform.return_value = SimpleNamespace(response_text="  \n")
    original = 'Answer.\n\n```interactive\n{"question": "unfinished"'
    send = AsyncMock(return_value=DeliveredMatrixEvent("$answer", {}))
    with (
        patch("mindroom.delivery_gateway.send_frozen_outcome", send),
        patch.object(interactive.logger, "warning") as warn,
    ):
        async with _reply_span(principal):
            outcome = await gateway.deliver_final(
                _stream_request(StreamCompletion(span=Segment(kind="answer", text=original))),
            )

    assert outcome.ending == Completed()
    assert outcome.final_visible_body == original
    assert send.await_args.args[2]["body"] == original
    transform.assert_awaited_once()
    warn.assert_called_once()
    assert warn.call_args.args == ("Interactive block not parsed",)


def test_memory_exposures_do_not_change_response_identity() -> None:
    """The private turn list is shared by views but not part of the key or its repr."""
    identity = ResponseIdentity("ai", _envelope(), "corr", "turn", ResponseSources(("$reply",), ("$reply",)))
    initial_hash = hash(identity)
    other = replace(identity, _memory_exposures=[])
    replace(identity)._memory_exposures.append(MemoryExposure("plugin:notes", "opaque"))
    assert identity._memory_exposures != other._memory_exposures
    assert identity == other
    assert hash(identity) == initial_hash
    assert repr(identity) == repr(other)
