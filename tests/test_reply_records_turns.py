"""Agent and team turns write their replies through durable records, at the ResponseRunner seam."""

from __future__ import annotations

import asyncio
import html
import json
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, BinaryIO
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from nio.crypto.attachments import decrypt_attachment
from structlog.testing import capture_logs

import mindroom.live_frames.publisher as live_publisher_module
import mindroom.streaming as streaming_module
from mindroom import reply_lifecycle as rl
from mindroom import reply_scope
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import SKIP_MENTIONS_KEY, TURN_RESTRICTIONS_KEY
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.dispatch_source import INTERACTIVE_SELECTION_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.models import DepartureSource, EventClass, EventKind, InboundEvent
from mindroom.event_journal.replies import ReplyStore
from mindroom.history.interrupted_replay import render_stopped_attempt
from mindroom.history.runtime import run_scope_compaction_with_lifecycle
from mindroom.history.types import (
    CompactionLifecycleStart,
    CompactionOutcome,
    HistoryScope,
    ResolvedHistoryExecutionPlan,
)
from mindroom.hooks.context import FinalResponseDraft, ResponseDraft
from mindroom.hooks.registry import HookRegistry
from mindroom.interactive_models import InteractiveSelection
from mindroom.live_frames.transport import LiveSendOutcome
from mindroom.llm.events import ReportedCall, ToolStarted
from mindroom.llm.media import Image
from mindroom.matrix.client_delivery import MatrixDeliveryFailure, MatrixDeliveryFailureKind, send_frozen_outcome
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.projected_events import projected_event
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    TOOL_TRACE_CONTENT_KEY,
)
from mindroom.mid_turn import MidTurnGate
from mindroom.participation import ParticipationDecision
from mindroom.reactive_triggers.matching import observed_room_message_denials
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import (
    _CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE,
    _RESTART_INTERRUPTED_RESPONSE_NOTE,
    TEAM_PLACEHOLDER,
    ProgressPermission,
    _format_stream_error_note,
    decode_presentation,
    render_body,
)
from mindroom.response_lifecycle import ResponseLifecycle, response_lifecycle_reservation_context
from mindroom.response_runner import ResponseRunner, _mid_turn_for_request
from mindroom.response_sources import Owned, ResponseSources, SourceFate, Unclaimed, UnclaimedReason
from mindroom.response_turn import skip_unapproved_attempt
from mindroom.runtime_shutdown import CONFIG_RELOAD_SHUTDOWN, SYNC_RESTART_SHUTDOWN, RuntimeShutdownIntent
from mindroom.tool_system.events import ToolTraceEntry, tool_markers_in_text
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import FixedReply, RevisionSnapshotChangedError, TurnRecord
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, TurnRestrictions
from mindroom.turn_store import SourcePreparation
from tests.agent_tool_helpers import tool_policy
from tests.bot_helpers import unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.journal_membership_helpers import admit_room_membership
from tests.response_runner_helpers import _bot, _envelope, _noop_typing, _plain_request, _target, streamed_answer
from tests.scripted_agent_helpers import PROBE_TOOL, registered_probe_tools
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import make_ingress_facts, message_origin
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.delivery_gateway import ResponseIdentity
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import ResponseTurnContext

pytestmark = pytest.mark.asyncio


async def _streaming_bot(tmp_path: Path) -> AgentBot:
    bot = _bot(tmp_path)
    # Startup makes this bot instance the owner of its replies, so a Stop finds its spans live.
    await bot._take_over_replies()
    # Ingress admitted the request, so the journal holds it pending until a reply settles it.
    await bot.journal_principal().admit(
        InboundEvent(
            event_id="$event",
            room_id="!room:localhost",
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=1,
            source={},
        ),
    )
    assert await bot._reply_runtime.store.is_pending("$event")
    unique_room_send_responses(bot.client)
    streaming = bot.config.defaults.streaming
    # Send a progress edit for every chunk: the throttle has no idle timer, so with any positive interval a chunk
    # yielded just after an edit can wait for a later chunk that a stalled stream never sends.
    streaming.update_interval = 0.0
    streaming.min_update_interval = 0.0
    streaming.max_idle = 0.0
    return bot


async def _reply(bot: AgentBot) -> rl.Reply:
    reply = await bot._reply_runtime.store.replies.for_sources(("$event",))
    assert reply is not None
    return reply


async def _span_outcomes(bot: AgentBot, reply: rl.Reply) -> list[rl.SpanOutcome | None]:
    return [span.outcome for span in await bot._reply_runtime.store.replies.spans(reply.reply_id)]


async def _pending_turn(bot: AgentBot, source: str = "$event") -> None:
    """Record the turn ingress persisted for ``source``; it names no reply event until it finishes."""
    turn = bot._turn_store.attach_response_context(
        TurnRecord.create([source], requester_id="@user:localhost"),
        history_scope=bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
        conversation_target=_target(),
    )
    await bot._turn_store.record_pending_turn(turn)


async def _stop(bot: AgentBot, event_id: str, receipt_order: int) -> asyncio.Task[bool]:
    """Start a Stop on the reply showing ``event_id``, as a Stop reaction does: through the turn's durable Stop."""
    await _pending_turn(bot)
    stop = asyncio.create_task(
        bot._user_stop_reconciler.finalize(event_id, receipt_order, room_id=_target().room_id),
    )

    async def recorded() -> None:
        # The reply's record is the only observable the Stop commits before it waits for the lock.
        while (await _reply(bot)).stop_receipt_order != receipt_order:  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    await asyncio.wait_for(recorded(), timeout=5)
    return stop


def _sent_bodies(bot: AgentBot) -> list[str]:
    bodies = []
    for call in bot.client.room_send.await_args_list:
        content = call.kwargs["content"]
        shown = content.get("m.new_content", content)
        bodies.append(str(tool_markers_in_text(shown).get("body", "")))
    return bodies


def _sent_statuses(bot: AgentBot) -> list[str | None]:
    """Return each message write's ``io.mindroom.stream_status``, following an edit into its replacement."""
    return [
        call.kwargs["content"].get("m.new_content", call.kwargs["content"]).get(STREAM_STATUS_KEY)
        for call in bot.client.room_send.await_args_list
    ]


async def _wait_until_sent(bot: AgentBot, body: str) -> None:
    """Return once Matrix shows ``body`` in one of the bot's messages."""
    while body not in _sent_bodies(bot):  # noqa: ASYNC110
        await asyncio.sleep(0.01)


def _model_stream(model: AsyncMock) -> Callable[..., AsyncIterator[str]]:
    """Return a turn stream that awaits ``model`` with the turn's inputs, then yields the answer it returns."""

    async def stream(*args: object, **kwargs: object) -> AsyncIterator[str]:
        yield await model(*args, **kwargs)

    return stream


async def test_streamed_answer_completes_its_reply(tmp_path: Path) -> None:
    """The placeholder, the progress edits, and the answer are one reply; its sources settle with the answer."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        for chunk in ("Hello", " there", ", friend."):
            yield chunk
            await asyncio.sleep(0.01)

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        fate = await runner.generate_response(_plain_request(_target()))

    assert fate == Owned()
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == "$sent1"
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED]
    assert render_body(decode_presentation(reply.presentation))[0] == "Hello there, friend."
    # Every write took the reply's sequence, and Matrix acknowledged the last one.
    assert reply.reply_sequence == reply.confirmed_seq
    assert reply.reply_sequence >= 3
    principal = bot._reply_runtime.store
    initial = await principal.load_matrix_delivery(delivery_id="$event", stage=DeliveryStage.INITIAL)
    final = await principal.load_matrix_delivery(delivery_id="$event", stage=DeliveryStage.FINAL)
    assert initial is not None
    assert final is not None
    assert (initial.reply_id, initial.reply_sequence) == (reply.reply_id, 1)
    assert final.reply_id == reply.reply_id
    assert final.reply_sequence == reply.reply_sequence
    assert not await principal.is_pending("$event")
    assert _sent_bodies(bot)[-1] == "Hello there, friend."


async def test_a_streamed_answer_that_fails_after_showing_content_reports_it(tmp_path: Path) -> None:
    """A failure after the stream showed its answer reports that answer as the visible response, not a placeholder."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        # A stream's first text is sent at once; the stream fails once Matrix shows it.
        yield "Hello there, friend."
        await _wait_until_sent(bot, "Hello there, friend.")
        msg = "failed after streaming"
        raise RuntimeError(msg)

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        fate = await runner.generate_response(_plain_request(_target()))

    assert fate == Owned()
    reply = await _reply(bot)
    assert reply.event_id is not None
    assert "Hello there, friend." in render_body(decode_presentation(reply.presentation))[0]


async def test_a_streamed_turn_that_fails_before_streaming_ends_with_its_error(tmp_path: Path) -> None:
    """A failure after the placeholder but before the stream starts edits the placeholder into the error."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with (
        patch_response_runner_module(should_use_streaming=AsyncMock(return_value=True), typing_indicator=_noop_typing),
        patch.object(DeliveryGateway, "deliver_stream", new=AsyncMock(side_effect=RuntimeError("setup failed"))),
    ):
        await runner.generate_response(_plain_request(_target()))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.FAILED
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.FAILED]
    assert _sent_bodies(bot) == ["Thinking...", "**[Response interrupted by an error: setup failed]**"]
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_blocking_answer_completes_its_reply(tmp_path: Path) -> None:
    """A non-streamed answer is the reply's terminal row."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer."))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert render_body(decode_presentation(reply.presentation))[0] == "A complete answer."
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED]
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_the_replys_settlement_alone_records_its_turn_answered(tmp_path: Path) -> None:
    """Settling the reply's sources records the turn answered in the ledger and its cache, with no acknowledgement path."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer."))

    record = await bot._turn_store.get_turn_record("$event")
    assert record is not None
    assert record.completed
    assert record.response_event_id is None
    assert await bot._turn_store.is_handled(_target().room_id, "$event")


async def test_stop_during_the_stream_cancels_the_reply_with_its_note(tmp_path: Path) -> None:
    """A Stop recorded on the reply cancels exactly its span, which writes the cancelled terminal row."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)
    # A Stop keeps only what the reply already showed, so it waits for the edit that shows "Partial".
    await asyncio.wait_for(_wait_until_sent(bot, "Partial"), timeout=5)
    reply = await _reply(bot)
    assert reply.event_id is not None
    stop = await _stop(bot, reply.event_id, 7)
    await asyncio.wait_for(response, timeout=5)
    assert await asyncio.wait_for(stop, timeout=5)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.CANCELLED
    assert not reply.unapplied_stop
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.CANCELLED]
    assert _sent_bodies(bot)[-1] == "Partial\n\n**[Response cancelled by user]**"
    # A reply that compacted nothing carries no compaction list on its note.
    assert COMPACTIONS_CONTENT_KEY not in _last_content(bot)
    assert not await bot._reply_runtime.store.is_pending("$event")


_COMPACTION_PLAN = ResolvedHistoryExecutionPlan(
    automatic_compaction=True,
    text_compaction_available=True,
    explicit_compaction_model=True,
    compaction_model_name="summary-model",
    replay_window_tokens=128_000,
    trigger_threshold_tokens=90_000,
    reserve_tokens=4_000,
    trigger_tokens=90_000,
    limit_tokens=100_000,
    summary_input_budget_tokens=60_000,
    compaction_timeout_seconds=60,
)


def _last_content(bot: AgentBot) -> dict[str, object]:
    """Return what the bot's last message write shows, following an edit into its replacement."""
    content = bot.client.room_send.await_args_list[-1].kwargs["content"]
    return content.get("m.new_content", content)


@pytest.mark.parametrize("ending", ["stop", "error"])
@pytest.mark.parametrize(("first_chunk", "phase"), [(None, "pre_turn"), ("Partial", "mid_turn")])
async def test_a_note_that_ends_a_compacting_reply_carries_its_compaction(
    tmp_path: Path,
    ending: str,
    first_chunk: str | None,
    phase: str,
) -> None:
    """A Stop during a compaction leaves it running on the reply's note; a compaction that failed lists its reason."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    compacting = asyncio.Event()

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        if first_chunk is not None:
            yield first_chunk
            await _wait_until_sent(bot, first_chunk)
        else:
            # Before any progress edit: only the placeholder shows.
            await _wait_until_sent(bot, "Thinking...")

        async def summarize(*_args: object) -> CompactionOutcome:
            if ending == "error":
                msg = "summary model failed"
                raise RuntimeError(msg)
            compacting.set()
            await asyncio.Event().wait()
            raise AssertionError

        await run_scope_compaction_with_lifecycle(
            mode="auto",
            session_id="session-1",
            scope=HistoryScope(kind="agent", scope_id="test_agent"),
            execution_plan=_COMPACTION_PLAN,
            history_budget=100_000,
            current_history_tokens=30_000,
            runs_before=20,
            compaction_lifecycle=ctx.compaction_lifecycle,
            compact=summarize,
        )
        msg = "model failed"
        raise RuntimeError(msg)
        yield "never"

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        if ending == "stop":
            await asyncio.wait_for(compacting.wait(), timeout=5)
            reply = await _reply(bot)
            assert reply.event_id is not None
            stop = await _stop(bot, reply.event_id, 7)
            assert await asyncio.wait_for(stop, timeout=5)
        await asyncio.wait_for(response, timeout=5)

    note = _last_content(bot)
    assert note[STREAM_STATUS_KEY] == ("cancelled" if ending == "stop" else "error")
    [entry] = note[COMPACTIONS_CONTENT_KEY]
    if ending == "stop":
        # Cut short, not failed: the client shows a running entry on a finished reply as interrupted.
        assert (entry["status"], entry["phase"]) == ("running", phase)
        assert "failure_reason" not in entry
        assert "duration_ms" not in entry
    else:
        assert (entry["status"], entry["phase"], entry["failure_reason"]) == ("failed", phase, "summary model failed")


async def test_a_stop_note_too_large_for_one_event_keeps_its_compactions_in_preview_and_sidecar(
    tmp_path: Path,
) -> None:
    """A note whose reply outgrew one event goes to a sidecar; the preview event and the sidecar both list compactions."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    uploads: dict[str, bytes] = {}

    async def upload(*, data_provider: Callable[[object, object], BinaryIO], **_kwargs: object) -> tuple[object, None]:
        uri = f"mxc://server/sidecar{len(uploads)}"
        uploads[uri] = data_provider(None, None).read()
        return nio.UploadResponse(uri), None

    bot.client.upload = AsyncMock(side_effect=upload)
    compacting = asyncio.Event()
    oversized_progress = asyncio.Event()
    send = bot.client.room_send.side_effect

    async def watched_send(*args: object, **kwargs: object) -> object:
        response = send(*args, **kwargs)
        content = kwargs["content"]
        if str(content.get("m.new_content", content).get("body", "")).startswith("Partial "):
            oversized_progress.set()
        return response

    bot.client.room_send.side_effect = watched_send

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Partial " + "x" * 70_000
        assert ctx.compaction_lifecycle is not None
        await ctx.compaction_lifecycle.start(
            CompactionLifecycleStart(
                mode="auto",
                session_id="session-1",
                scope="agent:test_agent",
                summary_model="summary-model",
                before_tokens=30_000,
                history_budget_tokens=100_000,
                runs_before=20,
            ),
        )
        compacting.set()
        await asyncio.Event().wait()
        yield "never"

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        await asyncio.wait_for(compacting.wait(), timeout=5)
        # Stop only once Matrix holds the oversized progress edit, so the note has a reply too large for one event.
        await asyncio.wait_for(oversized_progress.wait(), timeout=5)
        reply = await _reply(bot)
        assert reply.event_id is not None
        stop = await _stop(bot, reply.event_id, 7)
        assert await asyncio.wait_for(stop, timeout=5)
        await asyncio.wait_for(response, timeout=5)

    edit = bot.client.room_send.await_args_list[-1].kwargs["content"]
    preview = edit["m.new_content"]
    assert preview[STREAM_STATUS_KEY] == "cancelled"
    # A terminal write is frozen safe for an encrypted room, so its sidecar is encrypted.
    file = preview["file"]
    payload = decrypt_attachment(
        uploads[file["url"]],
        file["key"]["k"],
        file["hashes"]["sha256"],
        file["iv"],
    )
    sidecar = json.loads(payload)["m.new_content"]
    assert str(sidecar["body"]).endswith("**[Response cancelled by user]**")
    # The preview a client shows before hydration, its edit wrapper, and the sidecar it hydrates from all list it.
    for content in (preview, edit, sidecar):
        [entry] = content[COMPACTIONS_CONTENT_KEY]
        assert entry["status"] == "running"


async def test_a_progress_edit_written_ahead_after_a_stop_commits_is_never_sent(tmp_path: Path) -> None:
    """Only the Stop's note follows a committed Stop: an edit prepared before it is refused, not sent."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    write_ahead = ReplyStore.write_ahead
    hold = _FirstCallHold()
    permit = reply_scope.ReplyRuntime.write_ahead
    permissions: list[ProgressPermission] = []

    async def held_write_ahead(self: ReplyStore, **kwargs: object) -> object:
        # The edit carrying the later words reaches the records only once the Stop committed.
        if "words after it" in str(kwargs["shown"]):
            await hold.wait_if_first()
        return await write_ahead(self, **kwargs)  # type: ignore[arg-type]

    async def recorded_permit(self: reply_scope.ReplyRuntime, *args: object, **kwargs: object) -> ProgressPermission:
        permissions.append(await permit(self, *args, **kwargs))  # type: ignore[arg-type]
        return permissions[-1]

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Partial"
        await _wait_until_sent(bot, "Partial")
        yield " and the words after it"
        await asyncio.Event().wait()
        yield "never"

    with (
        patch.object(streaming_module, "time", wraps=time) as clock,
        patch.object(ReplyStore, "write_ahead", new=held_write_ahead),
        patch.object(reply_scope.ReplyRuntime, "write_ahead", new=recorded_permit),
        patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        # Exercise consecutive chunks at zero elapsed wall time without freezing asyncio.
        clock.time.return_value = 1000.0
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        await asyncio.wait_for(hold.holding.wait(), timeout=5)
        reply = await _reply(bot)
        assert reply.event_id is not None
        stop = await _stop(bot, reply.event_id, 7)
        hold.release.set()
        await asyncio.wait_for(response, timeout=5)
        assert await asyncio.wait_for(stop, timeout=5)

    assert not any("words after it" in body for body in _sent_bodies(bot))
    assert _sent_bodies(bot)[-1] == "Partial\n\n**[Response cancelled by user]**"
    assert (await _reply(bot)).state is rl.ReplyState.CANCELLED
    # The refused edit waits for the Stop's ending; refusing it as a failure would log a stream error.
    assert permissions == [ProgressPermission.SEND, ProgressPermission.DEFER]


async def test_a_stop_before_the_catch_up_after_frames_stopped_keeps_what_frames_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames that stop on their own queue a catch-up edit; a Stop before it is written ahead keeps their text."""
    bot = await _streaming_bot(tmp_path)
    streaming = bot.config.defaults.streaming
    streaming.update_interval = 60
    streaming.max_idle = 2.0
    frames: list[str] = []

    async def relays(_homeserver_url: str) -> bool:
        return True

    async def send_frame(
        _client: object,
        _room_id: str,
        frame: dict[str, object],
        **_kwargs: object,
    ) -> LiveSendOutcome:
        frames.append(json.dumps(frame))
        # The frame carrying the last words is refused, as one too large is: frames stop on their own.
        return LiveSendOutcome.STOP if "plus more" in frames[-1] else LiveSendOutcome.SENT

    monkeypatch.setattr(streaming_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(live_publisher_module, "send_live_frame", send_frame)
    monkeypatch.setattr(live_publisher_module, "_FRAME_INTERVAL_SECONDS", 0.01)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    write_ahead = ReplyStore.write_ahead
    hold = _FirstCallHold()

    async def held_write_ahead(self: ReplyStore, **kwargs: object) -> object:
        # The catch-up edit reaches the records only once the Stop committed.
        if "plus more" in str(kwargs["shown"]) and not kwargs.get("shown_live"):
            await hold.wait_if_first()
        return await write_ahead(self, **kwargs)  # type: ignore[arg-type]

    async def frame_shows(text: str) -> None:
        while not any(text in frame for frame in frames):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Partial"
        await frame_shows("Partial")
        yield " and the words after it"
        await frame_shows("words after it")
        yield " plus more"
        await asyncio.Event().wait()
        yield "never"

    with (
        patch.object(ReplyStore, "write_ahead", new=held_write_ahead),
        patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        await asyncio.wait_for(hold.holding.wait(), timeout=5)
        reply = await _reply(bot)
        assert reply.event_id is not None
        stop = await _stop(bot, reply.event_id, 7)
        hold.release.set()
        await asyncio.wait_for(response, timeout=5)
        assert await asyncio.wait_for(stop, timeout=5)

    # Only frames showed the later words, and no edit followed the Stop.
    assert not any("words after it" in body for body in _sent_bodies(bot)[:-1])
    # " plus more" is the accepted over-record: only the refused frame carried it.
    assert _sent_bodies(bot)[-1] == "Partial and the words after it plus more\n\n**[Response cancelled by user]**"


@pytest.mark.parametrize(
    ("ending", "note"),
    [
        ("stop", "**[Response cancelled by user]**"),
        ("error", "**[Response interrupted by an error: model failed]**"),
    ],
)
async def test_a_reply_ending_early_keeps_what_its_live_frames_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    note: str,
) -> None:
    """Frames show the text between durable edits; a Stop or failure keeps all of it above its note."""
    bot = await _streaming_bot(tmp_path)
    streaming = bot.config.defaults.streaming
    # Frames carry the progress: the next durable edit is a minute away.
    streaming.update_interval = 60
    streaming.max_idle = 2.0
    frames: list[str] = []

    async def relays(_homeserver_url: str) -> bool:
        return True

    async def send_frame(
        _client: object,
        _room_id: str,
        frame: dict[str, object],
        **_kwargs: object,
    ) -> LiveSendOutcome:
        frames.append(json.dumps(frame))
        return LiveSendOutcome.SENT

    monkeypatch.setattr(streaming_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(live_publisher_module, "send_live_frame", send_frame)
    monkeypatch.setattr(live_publisher_module, "_FRAME_INTERVAL_SECONDS", 0.01)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    shown_live = asyncio.Event()

    async def frame_shows(text: str) -> None:
        while not any(text in frame for frame in frames):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Partial"
        await frame_shows("Partial")
        yield " and the words after it"
        await frame_shows("words after it")
        if ending == "error":
            msg = "model failed"
            raise RuntimeError(msg)
        shown_live.set()
        await asyncio.Event().wait()
        yield "never"

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        if ending == "stop":
            await asyncio.wait_for(shown_live.wait(), timeout=5)
            reply = await _reply(bot)
            assert reply.event_id is not None
            stop = await _stop(bot, reply.event_id, 7)
            assert await asyncio.wait_for(stop, timeout=5)
        await asyncio.wait_for(response, timeout=5)

    # Only frames showed the later words; the edits before the ending held "Partial" alone.
    assert "words after it" not in "".join(_sent_bodies(bot)[:-1])
    assert _sent_bodies(bot)[-1] == f"Partial and the words after it\n\n{note}"


@pytest.mark.parametrize("adopt_acknowledgement", [False, True], ids=["fresh", "adopted"])
async def test_setup_failure_after_the_placeholder_shows_the_dispatch_error(
    tmp_path: Path,
    adopt_acknowledgement: bool,
) -> None:
    """A preparation failure after the placeholder fails the reply and delivers its error through the reply.

    The span ends while the turn still holds the conversation, so a claim
    waiting for it never finds the failed span current.
    """
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request = _plain_request(_target())
    if adopt_acknowledgement:
        ack_event_id, span_id = await _acknowledge_selection(bot)
        assert ack_event_id == "$sent1"
        assert span_id is not None
        request = replace(request, existing_event_id=ack_event_id, interactive_span_id=span_id)
    conversation = runner.lifecycle_coordinator._conversation_for(_target()).lock
    held_at_exit: list[bool] = []
    exit_span = runner._exit_span_on_error

    async def exit_holding(*args: object, **kwargs: object) -> None:
        held_at_exit.append(conversation.locked())
        await exit_span(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(runner, "_exit_span_on_error", new=exit_holding),
        patch.object(ResponseRunner, "prepare_response_runtime", new=AsyncMock(side_effect=RuntimeError("down"))),
        patch_response_runner_module(
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        # The failed reply's records own the sources, so the response returns instead of raising.
        assert await runner.generate_response(request) == Owned()

    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    assert reply.state is rl.ReplyState.FAILED
    assert reply.owed_write is None
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.FAILED]
    assert reply.confirmed_seq == reply.reply_sequence == 2
    assert not await bot._reply_runtime.store.is_pending("$event")
    assert _sent_statuses(bot) == [STREAM_STATUS_PENDING, STREAM_STATUS_ERROR]
    assert bot.client.room_send.await_args.kwargs["content"]["m.relates_to"]["event_id"] == reply.event_id
    assert held_at_exit == [True]


async def test_a_claimed_turn_returning_unended_releases_before_the_next_claim(tmp_path: Path) -> None:
    """A successful return that forgot its span releases it under the lock and keeps its sources pending."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    coordinator = runner.lifecycle_coordinator
    request = _plain_request(_target())
    first_claimed: asyncio.Future[reply_scope.SpanHandle] = asyncio.get_running_loop().create_future()
    return_unclaimed = asyncio.Event()
    ended_at_unlock: list[bool] = []

    async def leave_unended(*_args: object, **_kwargs: object) -> Unclaimed:
        handle = reply_scope.current_span()
        assert handle is not None
        first_claimed.set_result(handle)
        await return_unclaimed.wait()
        return Unclaimed(UnclaimedReason.NOTHING_TO_RUN)

    async def claim_again() -> None:
        assert ended_at_unlock == [True]
        async with runner.deps.replies.span_scope():
            await runner._claim_reply_span(request, history_scope=runner.deps.state_writer.history_scope())
            retried = reply_scope.current_span()
            assert retried is not None
            assert retried.span.kind is rl.SpanKind.REPLAY
            await runner.deps.delivery_gateway.end_reply_span(retried, reply_scope.release_decision(retried))

    lock = coordinator._conversation_for(_target()).lock
    unlock = lock.release
    with patch.object(runner, "_prepare_claimed_request", new=leave_unended):
        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(runner.generate_response(request))
            handle = await first_claimed
            reservation = await coordinator.reserve_response_lifecycle(request.response_envelope)

            def record_unlock() -> None:
                ended_at_unlock.append(handle.exited)
                unlock()

            with response_lifecycle_reservation_context(reservation), patch.object(lock, "release", new=record_unlock):
                return_unclaimed.set()
                await coordinator.run_locked_response(
                    target=_target(),
                    response_envelope=request.response_envelope,
                    pipeline_timing=None,
                    locked_operation=claim_again,
                )

    assert first.result() == Owned()
    assert await _span_outcomes(bot, await _reply(bot)) == [rl.SpanOutcome.RELEASED, rl.SpanOutcome.RELEASED]
    assert await bot._reply_runtime.store.is_pending("$event")


async def test_a_participation_turn_whose_preparation_fails_leaves_nothing_behind(tmp_path: Path) -> None:
    """The declined turn's reply ends while the conversation is held, and a restart sends nothing for it."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request = replace(_plain_request(_target()), participation=ParticipationConfig())
    with (
        patch.object(ResponseRunner, "prepare_response_runtime", new=AsyncMock(side_effect=RuntimeError("down"))),
        patch_response_runner_module(
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        # The declined reply's records own the sources.
        assert await runner.generate_response(request) == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.SUPPRESSED]
    assert _sent_bodies(bot) == []

    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    assert (await restarted._delivery_gateway.recover_deliveries()).complete
    assert _sent_bodies(restarted) == []


async def test_a_judged_turn_whose_approved_first_post_fails_keeps_its_sources_for_a_retry(tmp_path: Path) -> None:
    """A turn that chose to answer but could not post what goes first answers nothing, and its retry answers."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    posts: list[list[str]] = []

    async def post_first() -> None:
        posts.append(_sent_bodies(bot))
        if len(posts) == 1:
            msg = "homeserver down"
            raise RuntimeError(msg)

    async def respond() -> ParticipationDecision:
        return ParticipationDecision(action="respond", reason="asked")

    async def answer(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        assert ctx.participation is not None
        await ctx.participation.check(respond)
        return "An answer."

    async def judged(ctx: ResponseTurnContext, *args: object, **kwargs: object) -> AsyncIterator[str]:
        # Like the turn driver, a failure before the decision skips the attempt and yields nothing.
        try:
            async for text in streamed_answer(answer)(ctx, *args, **kwargs):
                yield text
        except RuntimeError:
            assert skip_unapproved_attempt(ctx.participation, reason="run_failed_before_decision") is not None

    request = replace(
        _plain_request(_target()),
        participation=ParticipationConfig(),
        on_participation_approved=post_first,
    )
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        stream_agent_response=judged,
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        assert await runner.generate_response(request) == Owned()
        # The failed post answered nothing: the source stays pending, for the journal to deliver again.
        assert _sent_bodies(bot) == []
        assert await bot._reply_runtime.store.is_pending("$event")
        assert not await bot._turn_store.is_handled(_target().room_id, "$event")
        assert await _span_outcomes(bot, await _reply(bot)) == [rl.SpanOutcome.RELEASED]

        assert await runner.generate_response(request) == Owned()

    # The retry posted first, before anything of the reply was sent, and then answered once.
    assert posts == [[], []]
    assert _sent_bodies(bot) == ["An answer."]
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_an_error_before_delivery_ends_the_reply_failed_without_a_retry(tmp_path: Path) -> None:
    """A failure before anything streamed shows its error and ends the turn, as a failure during delivery does."""
    bot = await _streaming_bot(tmp_path)
    # The error ends the reply, whose note answers the turn and whose records own its sources.
    assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=RuntimeError("model down"))) == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.FAILED
    assert reply.event_id == "$sent1"
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.FAILED]
    assert not await bot._reply_runtime.store.is_pending("$event")
    assert _sent_bodies(bot) == [
        "Thinking...",
        "**[Response interrupted by an error: model down]**",
    ]


async def test_sources_that_reach_an_ended_reply_again_run_nothing(tmp_path: Path) -> None:
    """A Stop can end the reply between the source gate and the claim: the turn adds neither an answer nor an error."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer."))
    completed = await _reply(bot)
    sends = len(_sent_bodies(bot))
    assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer.")) == Unclaimed(
        UnclaimedReason.NOTHING_TO_RUN,
    )

    assert await _reply(bot) == completed
    assert len(_sent_bodies(bot)) == sends


async def test_team_answer_completes_its_reply(tmp_path: Path) -> None:
    """A team answer is one reply under the team placeholder, ended by its answer row."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        team_response_stream=_model_stream(AsyncMock(return_value="Team answer.")),
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        fate = await runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=[bot.agent_name],
            team_mode="coordinate",
        )

    assert fate == Owned()
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == "$sent1"
    assert decode_presentation(reply.presentation).placeholder == TEAM_PLACEHOLDER
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED]
    assert _sent_bodies(bot) == [TEAM_PLACEHOLDER, "Team answer."]


async def test_streamed_team_answer_completes_its_reply(tmp_path: Path) -> None:
    """A streamed team document replaces its body on each tick; the reply records the last one."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        for chunk in ("Team", "Team answer."):
            yield chunk
            await asyncio.sleep(0.01)

    with patch_response_runner_module(
        team_response_stream=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        await runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=[bot.agent_name],
            team_mode="coordinate",
        )

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert render_body(decode_presentation(reply.presentation))[0] == _sent_bodies(bot)[-1]
    assert reply.reply_sequence == reply.confirmed_seq
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED]


def _regeneration(*, answer_event_id: str | None, edit_event_id: str = "$edit") -> ResponseRequest:
    """Return the request an edit of ``$event`` drives, regenerating the answer its turn record names."""
    target = _target()
    return replace(
        _plain_request(target),
        response_envelope=_envelope(target, source_event_id=edit_event_id),
        sources=ResponseSources(
            pending_event_ids=(edit_event_id,),
            logical_source_event_ids=("$event",),
        ),
        edit_regeneration=True,
        existing_event_id=answer_event_id,
    )


async def _answer(bot: AgentBot, request: ResponseRequest, answer: AsyncMock) -> SourceFate:
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        stream_agent_response=_model_stream(answer),
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        return await runner.generate_response(request)


async def _owe(bot: AgentBot, reply_id: str, **debt: object) -> None:
    await bot._reply_runtime.store.replies.update(
        reply_id,
        lambda reply: rl.Transition(outcome=rl.Outcome.APPLIED, reply=replace(reply, **debt)),
    )


async def test_a_note_the_outbox_cannot_take_is_dropped_not_retried_forever(tmp_path: Path) -> None:
    """In a room the bot left, an owed note has no row to become; the reply stops owing it."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    await admit_room_membership(bot.journal_principal(), _target().room_id, "leave", source=DepartureSource.LOCAL)
    owed = rl.OwedWrite(answered.last_span_id, rl.NoteKind.RESTART)
    await _owe(bot, answered.reply_id, owed_write=owed)
    sends = len(_sent_bodies(bot))

    await bot._delivery_gateway.settle_reply_debt(answered.reply_id)

    reply = await _reply(bot)
    assert reply.owed_write is None
    assert len(_sent_bodies(bot)) == sends
    assert await bot._reply_runtime.store.replies.with_pending_work() == ()


async def test_a_redaction_of_an_event_already_gone_is_done(tmp_path: Path) -> None:
    """An event the homeserver no longer has needs no redaction, so the reply stops owing one."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    await _owe(bot, answered.reply_id, redaction_pending=("$gone", "$kept"))

    async def redact(_room_id: str, event_id: str, *_args: object, **_kwargs: object) -> nio.RoomRedactError:
        if event_id == "$gone":
            return nio.RoomRedactError("Event not found", status_code="M_NOT_FOUND")
        return nio.RoomRedactError("Forbidden", status_code="M_FORBIDDEN")

    bot.client.room_redact = AsyncMock(side_effect=redact)
    await bot._delivery_gateway.settle_reply_debt(answered.reply_id)

    assert (await _reply(bot)).redaction_pending == ("$kept",)


@pytest.mark.parametrize("failure", ["no client", "transport error"])
async def test_a_redaction_that_cannot_reach_matrix_stays_owed(tmp_path: Path, failure: str) -> None:
    """A bot without a client, or a redaction that raised, leaves the event owed for the next settlement."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    await _owe(bot, answered.reply_id, redaction_pending=("$owed",))
    client = bot.client
    client.room_redact = AsyncMock(side_effect=OSError("connection reset"))
    if failure == "no client":
        bot.client = None

    with capture_logs() as logs:
        await bot._delivery_gateway.settle_reply_debt(answered.reply_id)

    assert (await _reply(bot)).redaction_pending == ("$owed",)
    assert client.room_redact.called is (failure == "transport error")
    # Only a redaction that reached Matrix and failed is worth a warning; no client yet is an expected state.
    assert any(log["event"] == "Owed reply redaction failed" for log in logs) is (failure == "transport error")


@dataclass
class _FirstCallHold:
    """Hold the first Matrix call until released; later calls go straight through."""

    holding: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait_if_first(self) -> None:
        if not self.holding.is_set():
            self.holding.set()
            await self.release.wait()


async def _settle_while_another_settlement_is_held(bot: AgentBot, reply_id: str, hold: _FirstCallHold) -> rl.Reply:
    """Settle a reply while an earlier settlement of it is held in Matrix; return the reply as the later one left it."""
    first = asyncio.create_task(bot._delivery_gateway.settle_reply_debt(reply_id))
    await asyncio.wait_for(hold.holding.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    async def settle_and_read() -> rl.Reply:
        await bot._delivery_gateway.settle_reply_debt(reply_id)
        return await _reply(bot)

    second = asyncio.create_task(settle_and_read())
    try:
        # A later settlement that does not wait for the held one has finished well within this time.
        await asyncio.wait({second}, timeout=0.2)
        assert not second.done(), "a settlement finished while an earlier one was still settling the same reply"
    finally:
        hold.release.set()
    await asyncio.wait_for(first, timeout=SETTLE_TIMEOUT_SECONDS)
    return await asyncio.wait_for(second, timeout=SETTLE_TIMEOUT_SECONDS)


async def test_overlapping_settlements_redact_an_owed_event_once(tmp_path: Path) -> None:
    """A settlement that starts while another is redacting the reply's event waits for it instead of redacting again."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    await _owe(bot, answered.reply_id, redaction_pending=("$owed",))
    hold = _FirstCallHold()

    async def redact(*_args: object, **_kwargs: object) -> nio.RoomRedactResponse:
        await hold.wait_if_first()
        return nio.RoomRedactResponse(event_id="$redaction", room_id=_target().room_id)

    bot.client.room_redact = AsyncMock(side_effect=redact)
    settled = await _settle_while_another_settlement_is_held(bot, answered.reply_id, hold)

    assert settled.redaction_pending == ()
    bot.client.room_redact.assert_awaited_once()


async def test_a_settlement_overlapping_a_note_delivery_returns_once_the_note_is_delivered(tmp_path: Path) -> None:
    """A settlement that starts while another sends the reply's owed note returns only after Matrix acknowledged it."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    await _owe(bot, answered.reply_id, owed_write=rl.OwedWrite(answered.last_span_id, rl.NoteKind.RESTART))
    sends = len(_sent_bodies(bot))
    hold = _FirstCallHold()
    send = bot.client.room_send.side_effect

    async def held_send(*args: object, **kwargs: object) -> object:
        await hold.wait_if_first()
        return send(*args, **kwargs)

    bot.client.room_send.side_effect = held_send
    settled = await _settle_while_another_settlement_is_held(bot, answered.reply_id, hold)

    assert settled.owed_write is None
    assert settled.confirmed_seq == settled.reply_sequence
    assert len(_sent_bodies(bot)) == sends + 1


async def test_a_note_that_could_not_be_prepared_yet_stays_owed(tmp_path: Path) -> None:
    """Only the outbox's refusal drops an owed note; one the gateway could not prepare is retried later."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    owed = rl.OwedWrite(answered.last_span_id, rl.NoteKind.RESTART)
    await _owe(bot, answered.reply_id, owed_write=owed)
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    with patch.object(type(gateway), "_deliver_rendered_reply_write", new=AsyncMock(return_value=None)) as deliver:
        await bot._delivery_gateway.settle_reply_debt(answered.reply_id)

    deliver.assert_awaited_once()
    assert (await _reply(bot)).owed_write == owed


async def test_regeneration_replaces_the_answer_of_the_same_reply(tmp_path: Path) -> None:
    """An edit regenerates the reply in place: one reply, a regeneration span, and the new answer as its body."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer."))

    assert await _answer(bot, _regeneration(answer_event_id="$sent1"), AsyncMock(return_value="Second answer.")) == (
        Owned()
    )

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == "$sent1"
    assert render_body(decode_presentation(reply.presentation))[0] == "Second answer."
    spans = await bot._reply_runtime.store.replies.spans(reply.reply_id)
    assert [(span.kind, span.outcome) for span in spans] == [
        (rl.SpanKind.TURN, rl.SpanOutcome.COMPLETED),
        (rl.SpanKind.REGENERATION, rl.SpanOutcome.COMPLETED),
    ]
    assert spans[-1].delivery_id == "$edit"
    # The regeneration edits the answer itself; no placeholder is sent over it.
    assert _sent_bodies(bot) == ["Thinking...", "First answer.", "Second answer."]


async def test_a_team_regeneration_streams_into_the_answer_it_replaces(tmp_path: Path) -> None:
    """An edit regenerates a team's answered reply as a stream when streaming applies, as it does an agent's."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        team_response_stream=_model_stream(AsyncMock(return_value="First answer.")),
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        await runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=[bot.agent_name],
            team_mode="coordinate",
        )

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        for chunk in ("Second", "Second answer."):
            yield chunk
            await asyncio.sleep(0.01)

    sends = len(_sent_bodies(bot))
    with patch_response_runner_module(
        team_response_stream=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        assert (
            await runner.generate_team_response_helper(
                _regeneration(answer_event_id="$sent1"),
                member_names=[bot.agent_name],
                team_mode="coordinate",
            )
            == Owned()
        )

    assert (await _reply(bot)).event_id == "$sent1"
    statuses = _sent_statuses(bot)[sends:]
    assert "streaming" in statuses
    assert statuses[-1] == "completed"
    assert _sent_bodies(bot)[-1] == "Second answer."


async def _admit_edit(bot: AgentBot) -> None:
    """Record the edit ingress admitted, which the regeneration takes as its source."""
    await bot.journal_principal().admit(
        InboundEvent(
            event_id="$edit",
            room_id="!room:localhost",
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=2,
            source={},
        ),
    )


async def test_regeneration_failing_before_its_first_write_keeps_the_old_answer(tmp_path: Path) -> None:
    """A model error before the regeneration shows anything keeps the old answer and settles the edit."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer."))
    before = await _reply(bot)
    await _admit_edit(bot)

    # The error ends the regeneration without a raise; the old answer still answers the edit.
    answered = await _answer(
        bot,
        _regeneration(answer_event_id="$sent1"),
        AsyncMock(side_effect=RuntimeError("model down")),
    )
    assert answered == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == "$sent1"
    assert reply.presentation == before.presentation
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED, rl.SpanOutcome.RESTORED]
    assert not await bot._reply_runtime.store.is_pending("$edit")
    assert _sent_bodies(bot) == ["Thinking...", "First answer."]


async def test_regeneration_setup_failure_releases_the_edit_without_overwriting_the_answer(tmp_path: Path) -> None:
    """A preparation error over a substantive answer is not treated as a placeholder failure."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer."))
    before = await _reply(bot)
    assert before.confirmed
    assert not before.placeholder_only
    await _admit_edit(bot)

    with (
        patch.object(ResponseRunner, "prepare_response_runtime", new=AsyncMock(side_effect=RuntimeError("down"))),
        pytest.raises(RuntimeError, match="down"),
    ):
        await _answer(bot, _regeneration(answer_event_id=before.event_id), AsyncMock())

    reply = await _reply(bot)
    assert reply.event_id == before.event_id
    assert reply.presentation == before.presentation
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED, rl.SpanOutcome.RELEASED]
    assert await bot._reply_runtime.store.is_pending("$edit")
    assert _sent_bodies(bot) == ["Thinking...", "First answer."]


async def test_an_edit_regenerates_in_place_the_streaming_answer_it_stopped(tmp_path: Path) -> None:
    """An edit stops a still-streaming answer as a Stop does, and its regeneration then rewrites that answer."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)
    streamed = await _reply(bot)
    assert streamed.event_id is not None
    await _pending_turn(bot)
    assert await bot._user_stop_reconciler.finalize(streamed.event_id, 5, room_id=_target().room_id)
    await asyncio.wait_for(response, timeout=5)
    await _admit_edit(bot)
    prune = AsyncMock()
    regeneration = replace(_regeneration(answer_event_id=streamed.event_id), on_reply_claimed=prune)

    assert await _answer(bot, regeneration, AsyncMock(return_value="Edited answer.")) == Owned()

    prune.assert_awaited_once()
    reply = await _reply(bot)
    assert reply.reply_id == streamed.reply_id
    assert reply.event_id == streamed.event_id
    assert reply.state is rl.ReplyState.COMPLETED
    assert _sent_bodies(bot)[-1] == "Edited answer."
    assert not await bot._reply_runtime.store.is_pending("$edit")


async def test_an_edit_before_the_create_is_acknowledged_regenerates_the_event_it_creates(tmp_path: Path) -> None:
    """An edit stops a reply whose placeholder Matrix has not acknowledged yet; its regeneration rewrites that event."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    sending = asyncio.Event()
    acknowledged = asyncio.Event()

    async def slow_homeserver(*args: object, **kwargs: object) -> object:
        sending.set()
        await acknowledged.wait()
        return await send_frozen_outcome(*args, **kwargs)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Original answer."
        await asyncio.Event().wait()
        yield "never"

    with (
        patch("mindroom.delivery_gateway.send_frozen_outcome", new=slow_homeserver),
        patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        await asyncio.wait_for(sending.wait(), timeout=5)
        creating = await _reply(bot)
        assert creating.event_id is None
        assert creating.possibly_shown is not None
        # The edit stops it through the bot's own wiring, which needs no event to find the reply.
        await bot._edit_regenerator.deps.stop_reply(creating, 7)
        acknowledged.set()
        await asyncio.wait_for(response, timeout=5)
    await _admit_edit(bot)

    assert await _answer(bot, _regeneration(answer_event_id=None), AsyncMock(return_value="Edited answer.")) == Owned()

    reply = await _reply(bot)
    assert reply.reply_id == creating.reply_id
    assert reply.event_id == "$sent1"
    assert reply.state is rl.ReplyState.COMPLETED
    spans = await bot._reply_runtime.store.replies.spans(reply.reply_id)
    assert [(span.kind, span.outcome) for span in spans] == [
        (rl.SpanKind.TURN, rl.SpanOutcome.CANCELLED),
        (rl.SpanKind.REGENERATION, rl.SpanOutcome.COMPLETED),
    ]
    assert _sent_bodies(bot) == ["Thinking...", "**[Response cancelled by user]**", "Edited answer."]
    assert not await bot._reply_runtime.store.is_pending("$edit")


async def test_an_eventless_regeneration_tells_the_mid_turn_judge_its_answer_may_show() -> None:
    """A regeneration whose reply's create is unacknowledged replaces what may show, not an empty reply."""
    gate = MidTurnGate(active_text=None, evaluate=AsyncMock())
    with patch("mindroom.response_runner.create_mid_turn_gate", return_value=gate):
        _mid_turn_for_request(_regeneration(answer_event_id=None), MagicMock(), MagicMock(), on_defer=AsyncMock())

    assert gate.visible_response_text is None


async def test_an_interrupted_regeneration_leaves_the_answer_it_replaced_shown(tmp_path: Path) -> None:
    """A regeneration cancelled before it wrote anything writes no note over the answer it was replacing."""
    bot = await _streaming_bot(tmp_path)
    assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer.")) == Owned()
    assert (await _reply(bot)).event_id == "$sent1"
    await _admit_edit(bot)
    sends = len(_sent_bodies(bot))
    preparing = asyncio.Event()

    async def stalled_prepare(*_args: object, **_kwargs: object) -> object:
        preparing.set()
        await asyncio.Event().wait()
        raise AssertionError

    with patch.object(ResponseRunner, "prepare_response_runtime", new=stalled_prepare):
        response = asyncio.create_task(
            _answer(bot, _regeneration(answer_event_id="$sent1"), AsyncMock(return_value="Never.")),
        )
        await asyncio.wait_for(preparing.wait(), timeout=5)
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response

    assert len(_sent_bodies(bot)) == sends
    reply = await _reply(bot)
    assert reply.current_span_id is None
    spans = await bot._reply_runtime.store.replies.spans(reply.reply_id)
    # Its sources wait for the retry, which regenerates with the same rollback.
    assert [(span.kind, span.outcome) for span in spans] == [
        (rl.SpanKind.TURN, rl.SpanOutcome.COMPLETED),
        (rl.SpanKind.REGENERATION, rl.SpanOutcome.RELEASED),
    ]


async def _acknowledge_selection(bot: AgentBot) -> tuple[str | None, str | None]:
    return await bot._visible_responses.deliver_selection_acknowledgement(
        TurnRecord.create(["$event"], requester_id="@user:localhost"),
        target=_target(),
        response_text="Thinking...",
        delivery_turn_id="$event",
        ai_run_content={},
    )


async def test_selection_answer_adopts_the_span_its_acknowledgement_created(tmp_path: Path) -> None:
    """The acknowledgement creates the reply; the answer runs in that same span and edits the acknowledgement."""
    bot = await _streaming_bot(tmp_path)
    ack_event_id, span_id = await _acknowledge_selection(bot)
    assert ack_event_id == "$sent1"
    assert span_id is not None
    acknowledged = await _reply(bot)
    assert acknowledged.placeholder_only
    assert acknowledged.current_span_id is None

    request = replace(
        _plain_request(_target()),
        existing_event_id=ack_event_id,
        interactive_span_id=span_id,
    )
    assert await _answer(bot, request, AsyncMock(return_value="Selected answer.")) == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == ack_event_id
    spans = await bot._reply_runtime.store.replies.spans(reply.reply_id)
    assert [(span.span_id, span.outcome) for span in spans] == [(span_id, rl.SpanOutcome.COMPLETED)]
    assert _sent_bodies(bot) == ["Thinking...", "Selected answer."]
    assert bot._reply_runtime.spans.claimed_span_ids() == frozenset()


async def test_a_selection_acknowledgement_is_pending_until_its_answer_completes_it(tmp_path: Path) -> None:
    """Clients show the thread as working from the acknowledgement on, as they do for a Thinking placeholder."""
    bot = await _streaming_bot(tmp_path)
    ack_event_id, span_id = await _acknowledge_selection(bot)
    assert _sent_statuses(bot) == [STREAM_STATUS_PENDING]

    request = replace(_plain_request(_target()), existing_event_id=ack_event_id, interactive_span_id=span_id)
    assert await _answer(bot, request, AsyncMock(return_value="Selected answer.")) == Owned()

    assert _sent_statuses(bot)[-1] == STREAM_STATUS_COMPLETED


async def test_a_selection_acknowledgement_wakes_no_agent_it_mentions(tmp_path: Path) -> None:
    """The acknowledgement echoes the member's selected value, so agents ignore any mention in it."""
    bot = await _streaming_bot(tmp_path)
    await _acknowledge_selection(bot)

    assert bot.client.room_send.await_args.kwargs["content"][SKIP_MENTIONS_KEY] is True


async def test_a_retried_acknowledgement_finds_the_reply_its_first_attempt_created(tmp_path: Path) -> None:
    """Sending the acknowledgement again resolves the first attempt's row; no second reply or message appears."""
    bot = await _streaming_bot(tmp_path)
    first = await _acknowledge_selection(bot)

    assert await _acknowledge_selection(bot) == first
    assert len(_sent_bodies(bot)) == 1
    # No task runs for an acknowledgement, so this instance expects none to register.
    assert bot._reply_runtime.spans.claimed_span_ids() == frozenset()


async def test_a_dispatch_failure_before_the_answer_ends_the_selection_reply(tmp_path: Path) -> None:
    """A failure before any span ran the selection shows the error on its acknowledgement and settles it."""
    bot = await _streaming_bot(tmp_path)
    ack_event_id, _span_id = await _acknowledge_selection(bot)
    assert ack_event_id is not None

    assert await bot._delivery_gateway.fail_reply_dispatch(ack_event_id, "[general] ⚠️ Error: lookup failed")

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.FAILED
    assert reply.owed_write is None
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.FAILED]
    assert _sent_bodies(bot)[-1] == "[general] ⚠️ Error: lookup failed"
    # The error edit ends the acknowledgement's pending state.
    assert _sent_statuses(bot) == [STREAM_STATUS_PENDING, STREAM_STATUS_ERROR]
    assert bot._reply_runtime.spans.claimed_span_ids() == frozenset()


@pytest.mark.parametrize("selection", [False, True])
async def test_stop_before_the_span_starts_its_task_cancels_it_before_the_model_runs(
    tmp_path: Path,
    *,
    selection: bool,
) -> None:
    """A Stop that reaches a span still preparing cancels its task the moment it registers.

    A selection's answer continues the span its acknowledgement created, which its claim makes stoppable.
    """
    bot = await _streaming_bot(tmp_path)
    request = _plain_request(_target())
    if selection:
        ack_event_id, span_id = await _acknowledge_selection(bot)
        request = replace(request, existing_event_id=ack_event_id, interactive_span_id=span_id)
    preparing = asyncio.Event()
    release = asyncio.Event()
    prepare = ResponseRunner.prepare_response_runtime

    async def slow_prepare(self: ResponseRunner, *args: object, **kwargs: object) -> object:
        preparing.set()
        await release.wait()
        return await prepare(self, *args, **kwargs)

    model = AsyncMock(return_value="An answer.")
    with patch.object(ResponseRunner, "prepare_response_runtime", new=slow_prepare):
        response = asyncio.create_task(_answer(bot, request, model))
        await asyncio.wait_for(preparing.wait(), timeout=5)
        stop = await _stop(bot, "$sent1", 7)
        release.set()
        await asyncio.wait_for(response, timeout=5)
        assert await asyncio.wait_for(stop, timeout=5)

    model.assert_not_awaited()
    assert bot._reply_runtime.spans.claimed_span_ids() == frozenset()
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.CANCELLED
    assert not reply.unapplied_stop
    assert _sent_bodies(bot)[-1] == "**[Response cancelled by user]**"
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_a_retry_whose_source_ended_settles_the_reply_its_earlier_attempt_left(tmp_path: Path) -> None:
    """The first gate's rejection of a terminal source ends the released reply, its interruption, through its records."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    preparing = asyncio.Event()

    async def stalled_prepare(*_args: object, **_kwargs: object) -> object:
        preparing.set()
        await asyncio.Event().wait()
        raise AssertionError

    with patch.object(ResponseRunner, "prepare_response_runtime", new=stalled_prepare):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        await asyncio.wait_for(preparing.wait(), timeout=5)
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response
    assert (await _reply(bot)).state is rl.ReplyState.ACTIVE

    retry = replace(
        _plain_request(_target()),
        existing_event_id="$sent1",
        prepare_source_turn=AsyncMock(return_value=SourcePreparation(invalid=("$event",))),
    )
    # The earlier reply ends through its records; no reply took this request's sources.
    assert await _answer(bot, retry, AsyncMock(return_value="Never.")) == Unclaimed(UnclaimedReason.TERMINAL_SOURCES)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.FAILED
    assert reply.redaction_pending == ()
    bot.client.room_redact.assert_not_awaited()
    assert _sent_bodies(bot) == [
        "Thinking...",
        "**[Response interrupted]**",
        "**[Response interrupted]**",
    ]


async def test_a_selection_whose_source_ended_before_its_claim_removes_the_acknowledgement(tmp_path: Path) -> None:
    """A selection the first gate rejects never leaves its acknowledgement saying it is still processing."""
    bot = await _streaming_bot(tmp_path)
    ack_event_id, span_id = await _acknowledge_selection(bot)
    selection = replace(
        _plain_request(_target()),
        existing_event_id=ack_event_id,
        interactive_span_id=span_id,
        prepare_source_turn=AsyncMock(return_value=SourcePreparation(invalid=("$event",))),
    )
    assert await _answer(bot, selection, AsyncMock(return_value="Never.")) == Unclaimed(
        UnclaimedReason.TERMINAL_SOURCES,
    )

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert reply.redaction_pending == ()
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.SUPPRESSED]
    bot.client.room_redact.assert_awaited_once()
    assert ack_event_id in (*bot.client.room_redact.await_args.args, *bot.client.room_redact.await_args.kwargs.values())
    assert _sent_bodies(bot) == ["Thinking..."]


async def test_a_selection_no_reply_took_does_not_leave_its_acknowledgement_processing(tmp_path: Path) -> None:
    """A selection whose requester lost access before its answer ran removes its pending acknowledgement."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    selections = bot._interactive_selections
    selection = InteractiveSelection(
        question_event_id="$question",
        question_text="Proceed?",
        selection_key="1",
        selected_label="Yes",
        selected_value="yes",
        thread_id=None,
    )
    room = MagicMock()
    room.room_id = "!room:localhost"

    with patch.object(type(runner.locked), "request_remains_authorized", AsyncMock(return_value=False)):
        handed_off = await selections._execute_admitted_interactive_selection(
            room,
            selection=selection,
            facts=make_ingress_facts("@user:localhost", source_kind=INTERACTIVE_SELECTION_SOURCE_KIND),
            source_event_id="$event",
            response_target=selections._interactive_selection_target(room.room_id, selection),
        )

    assert handed_off is False
    assert _sent_bodies(bot) == ["Thinking..."]
    reply = await _reply(bot)
    assert reply.terminal
    bot.client.room_redact.assert_awaited_once()


async def test_a_final_transform_is_what_the_reply_shows_from_then_on(tmp_path: Path) -> None:
    """The transformed whole reply is its frozen display; the span's own answer stays canonical."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    hooks = unwrap_extracted_collaborator(bot._delivery_gateway).deps.response_hooks

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Hello"

    async def shout(*, identity: ResponseIdentity, response_text: str) -> FinalResponseDraft:
        return FinalResponseDraft(
            response_text=response_text.upper() + "!",
            response_kind=identity.response_kind,
            envelope=identity.response_envelope,
        )

    with (
        patch.object(hooks, "apply_final_response_transform", new=shout),
        patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        await runner.generate_response(_plain_request(_target()))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert render_body(decode_presentation(reply.presentation))[0] == "Hello"
    assert reply.possibly_shown is not None
    assert render_body(decode_presentation(reply.possibly_shown))[0] == "HELLO!"
    assert _sent_bodies(bot)[-1] == "HELLO!"


async def test_a_suppressed_answer_removes_the_placeholder_its_reply_showed(tmp_path: Path) -> None:
    """A before-response hook that suppresses the answer ends the reply gone, its placeholder redacted."""
    bot = await _streaming_bot(tmp_path)
    hooks = unwrap_extracted_collaborator(bot._delivery_gateway).deps.response_hooks
    apply = hooks.apply_before_response

    async def suppressed(**kwargs: object) -> ResponseDraft:
        draft = await apply(**kwargs)  # type: ignore[arg-type]
        draft.suppress = True
        return draft

    with patch.object(hooks, "apply_before_response", new=suppressed):
        assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="Hidden.")) == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert reply.redaction_pending == ()
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.SUPPRESSED]
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == ["$sent1"]
    assert _sent_bodies(bot) == ["Thinking..."]
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_a_suppressed_reply_settles_its_sources_through_its_records_alone(tmp_path: Path) -> None:
    """The reply's suppression settles its sources; its response leaves its caller nothing to settle."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    hooks = unwrap_extracted_collaborator(bot._delivery_gateway).deps.response_hooks
    apply = hooks.apply_before_response

    async def suppressed(**kwargs: object) -> ResponseDraft:
        draft = await apply(**kwargs)  # type: ignore[arg-type]
        draft.suppress = True
        return draft

    with patch.object(hooks, "apply_before_response", new=suppressed):
        assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="Hidden.")) == Owned()

    assert not await bot._reply_runtime.store.is_pending("$event")
    assert await bot._turn_store.is_handled(_target().room_id, "$event")


async def test_a_silent_schedule_whose_hook_fails_reports_the_failure(tmp_path: Path) -> None:
    """A before-response hook keeps the silent draft private and its failure edits the pending parent."""
    bot = await _streaming_bot(tmp_path)
    hooks = unwrap_extracted_collaborator(bot._delivery_gateway).deps.response_hooks
    request = _plain_request(_target())
    task = {"task_id": "poll", "trigger_event_id": request.response_envelope.source_event_id}
    silent = replace(
        request,
        silent_schedule=task,
        response_envelope=replace(
            request.response_envelope,
            origin=message_origin(
                sender_id="@user:localhost",
                requester_id="@user:localhost",
                source_kind=SILENT_SCHEDULE_SOURCE_KIND,
            ),
        ),
    )

    with patch.object(hooks, "apply_before_response", side_effect=RuntimeError("hook down")) as broken:
        await _answer(bot, silent, AsyncMock(return_value="Hidden."))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.FAILED
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.FAILED]
    broken.assert_awaited_once()
    pending, error = [
        sent.kwargs["content"]
        for sent in bot.client.room_send.await_args_list
        if sent.kwargs["message_type"] == "m.room.message"
    ]
    assert pending["body"] == "Thinking..."
    assert pending[STREAM_STATUS_KEY] == STREAM_STATUS_PENDING
    assert error["m.new_content"]["body"] == "Response failed. Please retry."
    assert error["m.new_content"][STREAM_STATUS_KEY] == STREAM_STATUS_ERROR
    assert error["m.relates_to"] == {"rel_type": "m.replace", "event_id": reply.event_id}
    assert error["m.new_content"][SILENT_SCHEDULE_RUN_CONTENT_KEY] == {"version": 1, **task}
    assert not await bot._reply_runtime.store.is_pending("$event")


class _FlakyHomeserver:
    """Fails the first sends, then lets the real transport through."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.real = send_frozen_outcome
        self.refused = asyncio.Event()

    async def send(self, *args: object, **kwargs: object) -> object:
        if self.failures > 0:
            self.failures -= 1
            self.refused.set()
            return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "homeserver hiccup")
        return await self.real(*args, **kwargs)


async def test_an_answer_is_recorded_before_an_earlier_row_that_cannot_be_sent_yet(tmp_path: Path) -> None:
    """A placeholder Matrix refused twice does not cost the answer: both rows are owed and sent in order."""
    bot = await _streaming_bot(tmp_path)
    flaky = _FlakyHomeserver(failures=2)
    with patch("mindroom.delivery_gateway.send_frozen_outcome", new=flaky.send):
        assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer.")) == Owned()

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id is None
    assert bot.client.room_send.await_count == 0
    # The answer handed its sources over with its row; recovery delivers both rows in order.
    assert not await bot._reply_runtime.store.is_pending("$event")
    assert (await bot._delivery_gateway.recover_deliveries()).complete

    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    assert reply.confirmed_seq == reply.reply_sequence
    assert _sent_bodies(bot) == ["Thinking...", "A complete answer."]


async def test_a_retried_terminal_edit_resolves_to_the_row_it_recorded(tmp_path: Path) -> None:
    """A final edit Matrix refused once is retried as the same row, and the answer completes."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Hello there."

    flaky = _FlakyHomeserver(failures=0)
    real_send = flaky.real

    async def fail_terminal_once(*args: object, **kwargs: object) -> object:
        content = args[2] if len(args) > 2 else kwargs.get("content")
        if (
            isinstance(content, dict)
            and content.get("io.mindroom.stream_status") == "completed"
            and flaky.failures == 0
        ):
            flaky.failures = -1
            return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "homeserver hiccup")
        return await real_send(*args, **kwargs)

    with (
        patch("mindroom.delivery_gateway.send_frozen_outcome", new=fail_terminal_once),
        patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ),
    ):
        await runner.generate_response(_plain_request(_target()))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED]
    assert (await bot._delivery_gateway.recover_deliveries()).complete
    reply = await _reply(bot)
    assert reply.confirmed_seq == reply.reply_sequence
    assert _sent_bodies(bot)[-1] == "Hello there."


async def _blocked_stream(
    bot: AgentBot,
    first_chunk: str | None = "Partial",
    request: ResponseRequest | None = None,
) -> asyncio.Task[SourceFate]:
    """Start a streamed answer to ``request`` that shows ``first_chunk``, if any, and then waits until cancelled."""
    runner = unwrap_extracted_collaborator(bot._response_runner)
    streaming = asyncio.Event()

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        if first_chunk is not None:
            yield first_chunk
        streaming.set()
        await asyncio.Event().wait()
        yield "never"

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        response = asyncio.create_task(runner.generate_response(request or _plain_request(_target())))
        await asyncio.wait_for(streaming.wait(), timeout=5)
    return response


async def _coalesced_turn(bot: AgentBot) -> ResponseRequest:
    """Admit ``$event2`` after ``$event`` and return the turn that answers both, driven by the newer one."""
    await bot.journal_principal().admit(
        InboundEvent(
            event_id="$event2",
            room_id="!room:localhost",
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=2,
            source={},
        ),
    )
    return replace(
        _plain_request(_target(reply_to_event_id="$event2"), source_event_id="$event2"),
        sources=ResponseSources(("$event2", "$event"), ("$event", "$event2")),
    )


async def test_queued_edit_fixed_reply_hands_off_before_delivery(tmp_path: Path) -> None:
    """Release the dispatch lane after the last selection check without waiting for Matrix."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    handed_off = asyncio.Event()

    async def check_source(_history: object) -> SourcePreparation:
        assert not handed_off.is_set()
        return SourcePreparation()

    def handoff() -> None:
        bot.client.room_send.assert_not_awaited()
        handed_off.set()

    request = replace(
        _plain_request(_target()),
        source_event_revisions={"$event": (2, "$edit")},
        on_lifecycle_lock_acquired=handoff,
        prepare_source_turn=check_source,
    )
    assert await runner.deliver_fixed_reply(request, FixedReply("Unavailable.")) == Owned()
    assert handed_off.is_set()
    assert _sent_bodies(bot) == ["Unavailable."]


async def test_queued_edit_withdrawn_during_preparation_leaves_no_visible_reply(tmp_path: Path) -> None:
    """A replan can restore a command, whose recovery must not find a placeholder as its answer."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    handed_off = asyncio.Event()
    model = AsyncMock(return_value="Unreachable.")
    # Pass admission and the claimed history refresh, then lose the selection during payload preparation.
    request = replace(
        _plain_request(_target()),
        source_event_revisions={"$event": (2, "$edit")},
        on_lifecycle_lock_acquired=handed_off.set,
        prepare_source_turn=AsyncMock(
            side_effect=[SourcePreparation(), SourcePreparation(), RevisionSnapshotChangedError("withdrawn")],
        ),
    )
    with pytest.raises(RevisionSnapshotChangedError, match="withdrawn"):
        await _answer(bot, request, model)

    assert not handed_off.is_set()
    model.assert_not_awaited()
    bot.client.room_send.assert_not_awaited()
    reply = await _reply(bot)
    assert reply.event_id is None
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.SUPERSEDED]
    assert await bot.journal_principal().is_pending("$event")


@pytest.mark.parametrize("interruption", ["superseded", "restart"])
async def test_a_coalesced_turn_retried_message_by_message_answers_each(tmp_path: Path, interruption: str) -> None:
    """A retry that splits a coalesced turn continues its reply for the first message and answers the second anew."""
    bot = await _streaming_bot(tmp_path)
    coalesced = await _coalesced_turn(bot)
    response = None
    first_answer = "Answer one."
    if interruption == "superseded":
        # A redaction made the claimed turn's locked history stale, so its span ended with both sources pending.
        stale = AsyncMock(side_effect=[SourcePreparation(), RevisionSnapshotChangedError("stale")])
        with pytest.raises(RevisionSnapshotChangedError):
            await _answer(bot, replace(coalesced, prepare_source_turn=stale), AsyncMock(return_value="never"))
    else:
        response = await _blocked_stream(bot, "Partial", coalesced)
        # Once the reply showed "Partial", the replay continues it below that text.
        await asyncio.wait_for(_wait_until_sent(bot, "Partial"), timeout=5)
        first_answer = f"Partial\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nAnswer one."
        bot = _bot(tmp_path)
        unique_room_send_responses(bot.client)
        await bot._take_over_replies()
    # A thread's replay guard supersedes the older message by the newer one, which still waits to replay.
    assert await bot._delivery_gateway.supersede_replay(("$event",)) is False
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def second_answer(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "Second partial"
        # The second answer's first text is shown before the rest of it arrives.
        await _wait_until_sent(bot, "Second partial")
        yield " and the rest of it."

    try:
        # With the conversation idle, the retry dispatches each text message as its own turn.
        assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="Answer one.")) == Owned()
        sent_before_second = len(_sent_bodies(bot))
        second = _plain_request(_target(reply_to_event_id="$event2"), source_event_id="$event2")
        with patch_response_runner_module(
            stream_agent_response=second_answer,
            should_use_streaming=AsyncMock(return_value=True),
            typing_indicator=_noop_typing,
        ):
            assert await asyncio.wait_for(runner.generate_response(second), timeout=SETTLE_TIMEOUT_SECONDS) == Owned()
    finally:
        if response is not None:
            response.cancel()
            with suppress(asyncio.CancelledError):
                await response
    first_reply = await _reply(bot)
    second_reply = await bot._reply_runtime.store.replies.for_sources(("$event2",))
    assert second_reply is not None
    assert second_reply.reply_id != first_reply.reply_id
    assert second_reply.state is rl.ReplyState.COMPLETED
    assert second_reply.event_id not in {None, first_reply.event_id}
    # The second answer is its own message; the first answer's message is never rewritten.
    second_sends = [call.kwargs["content"] for call in bot.client.room_send.await_args_list[sent_before_second:]]
    assert [content.get("m.relates_to", {}).get("event_id") for content in second_sends[1:]] == [
        second_reply.event_id,
    ] * (len(second_sends) - 1)
    assert _sent_bodies(bot)[sent_before_second - 1] == first_answer
    assert _sent_bodies(bot)[-1] == "Second partial and the rest of it."
    assert not await bot._reply_runtime.store.is_pending("$event2")


async def test_a_stop_on_a_running_reply_does_not_wait_for_its_conversation(tmp_path: Path) -> None:
    """The reply's records take the Stop at once, without waiting for the conversation or naming it on the turn."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)
    # A Stop keeps only what the reply already showed, so it waits for the edit that shows "Partial".
    await asyncio.wait_for(_wait_until_sent(bot, "Partial"), timeout=5)
    reply = await _reply(bot)
    assert reply.event_id is not None
    await _pending_turn(bot)

    assert await bot._user_stop_reconciler.finalize(reply.event_id, 7, room_id=_target().room_id)
    assert (await _reply(bot)).stop_receipt_order == 7

    await asyncio.wait_for(response, timeout=5)
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.CANCELLED
    assert _sent_bodies(bot)[-1] == "Partial\n\n**[Response cancelled by user]**"


def _stop_reaction(reacts_to: str) -> MagicMock:
    return MagicMock(key="🛑", reacts_to=reacts_to, sender="@user:localhost", event_id="$stop")


async def test_a_stop_reaction_reaches_a_running_reply_only_in_its_room(tmp_path: Path) -> None:
    """A running reply's records accept its Stop reaction; the same event named from another room is left alone."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)
    reply = await _reply(bot)
    assert reply.event_id is not None
    await _pending_turn(bot)
    dispatcher = bot._reaction_dispatcher
    with (
        patch.object(bot._journal_dispatcher, "claim_semantic_consumer", new=AsyncMock()),
        patch.object(bot._journal_dispatcher, "receipt_order", new=AsyncMock(return_value=7)),
    ):
        elsewhere = MagicMock(room_id="!elsewhere:localhost")
        assert not await dispatcher._maybe_handle_stop_reaction(
            elsewhere,
            _stop_reaction(reply.event_id),
            None,
            "@user:localhost",
        )
        here = MagicMock(room_id=_target().room_id)
        with capture_logs() as logs:
            assert await dispatcher._maybe_handle_stop_reaction(
                here,
                _stop_reaction(reply.event_id),
                None,
                "@user:localhost",
            )

    await asyncio.wait_for(response, timeout=5)
    assert (await _reply(bot)).state is rl.ReplyState.CANCELLED
    assert [entry["room_id"] for entry in logs if entry["event"] == "Stop requested for message"] == [reply.room_id]


async def test_a_stop_before_the_create_is_acknowledged_applies_when_it_is(tmp_path: Path) -> None:
    """A Stop on the event a reply's create is still sending waits for that create, then cancels the reply."""
    bot = await _streaming_bot(tmp_path)
    # The homeserver created the placeholder, but its answers keep failing.
    flaky = _FlakyHomeserver(failures=1_000)
    with patch("mindroom.delivery_gateway.send_frozen_outcome", new=flaky.send):
        # The answer shows nothing yet: its first text would be a create this
        # homeserver refuses, which fails the stream before the Stop arrives.
        response = await _blocked_stream(bot, first_chunk=None)
        await asyncio.wait_for(flaky.refused.wait(), timeout=5)
        reply = await _reply(bot)
        assert reply.event_id is None
        await _pending_turn(bot)

        # The user reacted to the event the homeserver did create.
        assert await bot._user_stop_reconciler.accepts_reply_stop("$sent1", _target().room_id)
        assert await bot._user_stop_reconciler.finalize("$sent1", 7, room_id=_target().room_id)
        assert (await _reply(bot)).stop_receipt_order is None
        pending = await bot._turn_store.get_turn_record("$event")
        assert pending is not None
        assert not pending.completed

    first_recovery = await bot._delivery_gateway.recover_deliveries()
    assert first_recovery.recovered >= 1
    # Recovering the create applies the Stop, so the live response may already be sending the final edit.
    assert all(
        (item.delivery_id, item.stage) == ("$event", DeliveryStage.FINAL)
        for item in first_recovery.unsent
        if item.stage is not None
    )
    await asyncio.wait_for(response, timeout=5)
    assert (await bot._delivery_gateway.recover_deliveries()).complete
    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    assert reply.state is rl.ReplyState.CANCELLED
    assert reply.stop_receipt_order == 7
    assert not reply.unapplied_stop


async def test_a_stop_reaches_a_reply_whose_attempt_created_its_event(tmp_path: Path) -> None:
    """With no placeholder shown, the stream's first text creates the event inside the attempt; its Stop still cancels the span."""
    bot = await _streaming_bot(tmp_path)

    async def created() -> rl.Reply:
        while (reply := await _reply(bot)).event_id is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return reply

    # The placeholder's send fails, so the attempt starts without an event.
    flaky = _FlakyHomeserver(failures=1)
    with patch("mindroom.delivery_gateway.send_frozen_outcome", new=flaky.send):
        response = await _blocked_stream(bot)
        reply = await asyncio.wait_for(created(), timeout=5)
        assert reply.event_id is not None
        stop = await _stop(bot, reply.event_id, 7)
        await asyncio.wait_for(response, timeout=5)
        assert await asyncio.wait_for(stop, timeout=5)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.CANCELLED
    assert not reply.unapplied_stop
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.CANCELLED]
    # The attempt's first create sent the placeholder row the turn still owed, so its text never reached Matrix:
    # the cancellation note follows only what the reply showed.
    assert _sent_bodies(bot) == ["Thinking...", "**[Response cancelled by user]**"]


async def test_a_stop_after_the_answer_was_written_changes_nothing(tmp_path: Path) -> None:
    """A Stop that reaches a reply after its terminal row is satisfied by it: the answer stands, with no note."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="A complete answer."))
    answered = await _reply(bot)
    assert answered.event_id is not None
    sent = len(bot.client.room_send.await_args_list)

    assert await bot._user_stop_reconciler.finalize(answered.event_id, 7, room_id=_target().room_id)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.stop_receipt_order == 7
    assert not reply.unapplied_stop
    assert reply.presentation == answered.presentation
    assert reply.owed_write is None
    assert len(bot.client.room_send.await_args_list) == sent


async def test_a_stop_after_a_restart_cancels_the_reply_the_old_instance_left(tmp_path: Path) -> None:
    """An owed Stop note after restart keeps the partial reply and its denials for a bot-inclusive watch."""
    old = await _streaming_bot(tmp_path)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))
    request = _plain_request(_target())
    envelope = request.response_envelope
    origin = replace(envelope.origin, restrictions=restrictions)
    request = replace(request, response_envelope=replace(envelope, origin=origin))

    async def shown_with_button() -> rl.Reply:
        while (reply := await _reply(old)).stop_button_event_id is None or "Partial" not in _sent_bodies(old):  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return reply

    with patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)):
        response = await _blocked_stream(old, request=request)
        left = await asyncio.wait_for(shown_with_button(), timeout=5)
    assert left.event_id is not None

    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    try:
        # Its source is still pending, so the reply waits for its replay; no span runs it.
        waiting = await _reply(restarted)
        assert waiting.state is rl.ReplyState.ACTIVE
        assert waiting.current_span_id is None
        stop = await _stop(restarted, left.event_id, 7)
        assert await asyncio.wait_for(stop, timeout=5)
        assert (await restarted._delivery_gateway.recover_deliveries()).complete

        reply = await _reply(restarted)
        assert reply.state is rl.ReplyState.CANCELLED
        assert not reply.unapplied_stop
        assert reply.owed_write is None
        assert reply.stop_button_event_id is None
        assert reply.redaction_pending == ()
        assert _sent_bodies(restarted)[-1] == "Partial\n\n**[Response cancelled by user]**"
        final = await restarted.journal_principal().load_matrix_delivery(
            delivery_id="$event",
            stage=DeliveryStage.FINAL,
        )
        assert final is not None
        assert final.payload is not None
        assert final.edits_event_id == left.event_id
        replacement = visible_content_from_content(final.payload)
        assert final.payload[TURN_RESTRICTIONS_KEY] == replacement[TURN_RESTRICTIONS_KEY] == restrictions.to_dict()
        assert replacement["body"] == "Partial\n\n**[Response cancelled by user]**"
        sender = entity_ids(restarted.config, restarted.runtime_paths)["general"].full_id
        assert sender == restarted.client.user_id
        # The actual matcher watch_room calls for include_bots=True, on the latest visible replacement.
        observed = observed_room_message_denials(
            sender,
            replacement,
            config=restarted.config,
            runtime_paths=restarted.runtime_paths,
        )
        assert observed.denied == frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY})
        assert not observed.no_tools
        assert [call.args[1] for call in restarted.client.room_redact.await_args_list] == [left.stop_button_event_id]
        assert not await restarted._reply_runtime.store.is_pending("$event")
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def _restarted_after_partial(
    tmp_path: Path,
    shown_text: str | None = "Partial",
    *,
    replaced_by: RuntimeShutdownIntent | None = None,
) -> tuple[AgentBot, asyncio.Task[SourceFate]]:
    """Stop an instance while its reply shows ``shown_text``, or only its placeholder; return the one that took over.

    ``replaced_by`` stops it as that in-process replacement does; otherwise the process stops with it.
    """
    old = await _streaming_bot(tmp_path)
    response = await _blocked_stream(old, shown_text)

    async def shown() -> None:
        while (shown_text or "Thinking") not in "".join(_sent_bodies(old)):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    await asyncio.wait_for(shown(), timeout=5)
    if replaced_by is not None:
        await old.stop(shutdown_intent=replaced_by)
    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    return restarted, response


async def test_a_replay_continues_below_what_a_restart_stopped_and_tells_the_model(tmp_path: Path) -> None:
    """The stopped text stays above the continuation, and the replayed turn is told what that attempt showed."""
    restarted, response = await _restarted_after_partial(tmp_path)
    prompts: list[str] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        prompts.append(html.unescape(str(ctx.model_prompt)))
        yield "The complete report."

    runner = unwrap_extracted_collaborator(restarted._response_runner)
    try:
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            await runner.generate_response(_plain_request(_target()))

        (prompt,) = prompts
        account = prompt.split('<item key="interrupted_attempt" cache_policy="volatile">\n', 1)[1]
        assert account.startswith("Your reply to the current message was interrupted by a restart before it finished.")
        assert "Partial" in account
        # The stopped attempt made no tool call, so the account names none.
        assert "tool calls below" not in account
        assert _sent_bodies(restarted)[-1] == f"Partial\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nThe complete report."
        # The replay streams below what the restart stopped, though its requester is away.
        assert _sent_statuses(restarted) == ["streaming", "completed"]
        assert not await restarted._reply_runtime.store.is_pending("$event")
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def _replayed_body(bot: AgentBot, response: asyncio.Task[SourceFate]) -> str:
    """Replay the turn ``response`` left pending on ``bot``; return the body it ended with."""

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "The complete report."

    try:
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            await unwrap_extracted_collaborator(bot._response_runner).generate_response(_plain_request(_target()))
        return _sent_bodies(bot)[-1]
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


@pytest.mark.parametrize(
    ("replaced_by", "note"),
    [
        (CONFIG_RELOAD_SHUTDOWN, _CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE),
        # A replacement no config edit caused, as an MCP catalog refresh's, says what it always said.
        (SYNC_RESTART_SHUTDOWN, _RESTART_INTERRUPTED_RESPONSE_NOTE),
    ],
    ids=["config_reload", "other_replacement"],
)
async def test_a_replay_after_a_config_reload_replaced_the_agent_names_the_config_change(
    tmp_path: Path,
    replaced_by: RuntimeShutdownIntent,
    note: str,
) -> None:
    """A config reload replaces only the agent, so its successor's note says so rather than blaming a service restart."""
    restarted, response = await _restarted_after_partial(tmp_path, replaced_by=replaced_by)

    assert await _replayed_body(restarted, response) == f"Partial\n\n{note}\n\nThe complete report."


async def test_a_config_reload_does_not_rename_what_an_earlier_restart_stopped(tmp_path: Path) -> None:
    """The note names the stop of the span a replay continues, not of the instance that owned the reply last."""
    owner, response = await _restarted_after_partial(tmp_path)
    # The instance that took over after the restart is replaced before it replays the reply.
    await owner.stop(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
    replacement = _bot(tmp_path)
    unique_room_send_responses(replacement.client)
    await replacement._take_over_replies()

    body = await _replayed_body(replacement, response)

    assert body == f"Partial\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nThe complete report."


async def test_a_retried_start_keeps_naming_the_config_change(tmp_path: Path) -> None:
    """A replacement whose start runs again still names the config reload that stopped the reply."""
    restarted, response = await _restarted_after_partial(tmp_path, replaced_by=CONFIG_RELOAD_SHUTDOWN)
    await restarted._take_over_replies()

    body = await _replayed_body(restarted, response)

    assert body == f"Partial\n\n{_CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE}\n\nThe complete report."


@pytest.mark.parametrize("config_reload", [False, True], ids=["restart", "config_reload"])
async def test_an_owed_restart_note_names_why_its_own_span_stopped(tmp_path: Path, config_reload: bool) -> None:
    """A restart note owed for a reply names a config change only when a config reload replaced that span's instance."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    answered = await _reply(bot)
    if config_reload:
        bot._reply_runtime.retire_for_config_change()
    await _owe(bot, answered.reply_id, owed_write=rl.OwedWrite(answered.last_span_id, rl.NoteKind.RESTART))

    await bot._delivery_gateway.settle_reply_debt(answered.reply_id)

    note = _CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE if config_reload else _RESTART_INTERRUPTED_RESPONSE_NOTE
    assert _sent_bodies(bot)[-1] == f"An answer.\n\n{note}"


async def _stopped_in_a_tool(bot: AgentBot, *, runs: bool = True) -> asyncio.Task[SourceFate]:
    """Start a reply that shows its `counter` call running and never returns.

    The tool policy records the call as started when it ``runs``; otherwise the reply stops before the call starts.
    """
    bridge = tool_policy(HookRegistry.empty())

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[object]:
        yield ToolStarted(ReportedCall(tool_call_id="call-1", tool_name="counter", tool_args={}))
        if runs:
            await bridge("counter", asyncio.Event().wait, {})
        await asyncio.Event().wait()
        yield "never"

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        response = asyncio.create_task(
            unwrap_extracted_collaborator(bot._response_runner).generate_response(_plain_request(_target())),
        )

        async def running() -> None:
            while not any("🔧 `counter` [1] ⏳" in body for body in _sent_bodies(bot)):  # noqa: ASYNC110
                await asyncio.sleep(0.01)

        await asyncio.wait_for(running(), timeout=5)
    return response


def _last_trace_events(bot: AgentBot) -> list[dict[str, object]]:
    content = bot.client.room_send.await_args_list[-1].kwargs["content"]
    return content.get("m.new_content", content)[TOOL_TRACE_CONTENT_KEY]["events"]


@pytest.mark.parametrize("runs", [True, False])
async def test_a_replay_no_longer_shows_the_call_its_stopped_attempt_left_running_as_running(
    tmp_path: Path,
    runs: bool,
) -> None:
    """Nothing completes the stopped attempt's call, so it loses its hourglass; only its record tells the model of it."""
    old = await _streaming_bot(tmp_path)
    response = await _stopped_in_a_tool(old, runs=runs)
    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    prompts: list[str] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        prompts.append(html.unescape(str(ctx.model_prompt)))
        yield "The complete report."

    try:
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            await unwrap_extracted_collaborator(restarted._response_runner).generate_response(
                _plain_request(_target()),
            )

        (prompt,) = prompts
        account = prompt.split('<item key="interrupted_attempt" cache_policy="volatile">\n', 1)[1]
        assert ("The `counter` tool was still running" in account) is runs
        assert "The `counter` tool finished" not in account
        assert "their effects stand" not in account
        assert ("do not report it as succeeded unless verified" in account) is runs
        assert _sent_bodies(restarted)[-1] == (
            f"🔧 `counter` [1]\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nThe complete report."
        )
        [event] = _last_trace_events(restarted)
        assert event["type"] == "tool_call_completed"
        assert event["is_error"] is True
        assert event["result_preview"] == "Interrupted before returning a result; outcome unknown."
        recorded = await restarted._reply_runtime.reply_tool_calls((await _reply(restarted)).reply_id)
        assert [entry.type for entry in recorded] == (["tool_call_started"] if runs else [])
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_a_stop_during_a_tool_call_no_longer_shows_it_as_running(tmp_path: Path) -> None:
    """The cancelled reply keeps the call's marker without the hourglass."""
    bot = await _streaming_bot(tmp_path)
    response = await _stopped_in_a_tool(bot)
    reply = await _reply(bot)
    assert reply.event_id is not None
    await _pending_turn(bot)

    assert await bot._user_stop_reconciler.finalize(reply.event_id, 7, room_id=_target().room_id)
    await asyncio.wait_for(response, timeout=5)

    assert _sent_bodies(bot)[-1] == "🔧 `counter` [1]\n\n**[Response cancelled by user]**"
    [event] = _last_trace_events(bot)
    assert event["type"] == "tool_call_completed"
    assert event["is_error"] is True


async def test_a_provider_tool_call_keeps_its_id_in_the_reply_cards_and_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real start and completion events carry the same provider ID as the span's durable tool call."""
    call_id = "provider-save-id"
    model = ScriptedModel([calls(tool_call("save_file", call_id, file_name="report.txt")), answer("Saved.")])
    install_model_providers(monkeypatch, {"default": model})
    finish = asyncio.Event()

    with (
        registered_probe_tools() as probe,
        patch_response_runner_module(should_use_streaming=AsyncMock(return_value=True), typing_indicator=_noop_typing),
    ):

        async def finish_tool() -> str:
            probe.running.set()
            await finish.wait()
            return "Saved the report."

        monkeypatch.setattr(probe, "_keep_running", staticmethod(finish_tool))
        bot = await _streaming_bot(tmp_path)
        bot.config.agents["general"].tools = [PROBE_TOOL]
        bot.config.background_tool_jobs.enabled = False
        runner = unwrap_extracted_collaborator(bot._response_runner)
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        try:
            await asyncio.wait_for(probe.running.wait(), timeout=5)
            await asyncio.wait_for(_wait_until_sent(bot, "🔧 `save_file` [1] ⏳"), timeout=5)
            reply = await _reply(bot)
            _, (pending,) = render_body(decode_presentation(reply.possibly_shown or reply.presentation))
            (started,) = await bot._reply_runtime.reply_tool_calls(reply.reply_id)
            assert pending.type == started.type == "tool_call_started"
            assert pending.tool_call_id == started.tool_call_id == call_id

            finish.set()
            assert await asyncio.wait_for(response, timeout=5) == Owned()
            [card] = _last_trace_events(bot)
            (completed,) = await bot._reply_runtime.reply_tool_calls(reply.reply_id)
            assert card["type"] == completed.type == "tool_call_completed"
            assert card["tool_call_id"] == completed.tool_call_id == pending.tool_call_id
        finally:
            response.cancel()
            with suppress(asyncio.CancelledError):
                await response


@pytest.mark.parametrize("ending", ["replay", "stop", "owed_stop"])
@pytest.mark.parametrize("completed", [True, False], ids=["completed-with-no-output", "unconfirmed"])
async def test_stale_pending_card_resolves_to_its_durable_tool_outcome(
    tmp_path: Path,
    ending: str,
    completed: bool,
) -> None:
    """A tool can complete durably before its completion edit ever reaches Matrix."""
    old = await _streaming_bot(tmp_path)
    response = await _stopped_in_a_tool(old, runs=False)
    try:
        reply = await _reply(old)
        assert reply.event_id is not None
        assert _last_trace_events(old)[0]["type"] == "tool_call_started"
        await old._reply_runtime.store.replies.record_tool_call(
            span_id=reply.last_span_id,
            call_id="call-1",
            entry_json=reply_scope._entry_json(
                ToolTraceEntry(
                    type="tool_call_completed" if completed else "tool_call_started",
                    tool_name="counter",
                    tool_call_id="call-1",
                ),
            ),
            now_ns=1,
        )
        owner = old
        if ending != "stop":
            owner = _bot(tmp_path)
            unique_room_send_responses(owner.client)
            await owner._take_over_replies()
        if ending == "replay":
            await _replayed_body(owner, response)
        else:
            await _pending_turn(owner)
            assert await owner._user_stop_reconciler.finalize(reply.event_id, 7, room_id=_target().room_id)
            if ending == "stop":
                await asyncio.wait_for(response, timeout=5)
            assert await owner._delivery_gateway.settle_reply_debt(reply.reply_id)

        [event] = _last_trace_events(owner)
        assert event["type"] == "tool_call_completed"
        assert "⏳" not in _sent_bodies(owner)[-1]
        if completed:
            assert "is_error" not in event
            assert "result_preview" not in event
        else:
            assert event["is_error"] is True
            assert event["result_preview"] == "Interrupted before returning a result; outcome unknown."
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_a_replay_of_an_attempt_that_showed_only_its_placeholder_is_warned_its_work_is_unknown(
    tmp_path: Path,
) -> None:
    """Nothing shown is not proof nothing was done: the replayed turn is warned before repeating side effects."""
    restarted, response = await _restarted_after_partial(tmp_path, None)
    prompts: list[str] = []

    async def answer(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        prompts.append(html.unescape(str(ctx.model_prompt)))
        return "The complete report."

    try:
        await _answer(restarted, _plain_request(_target()), AsyncMock(side_effect=answer))

        (prompt,) = prompts
        account = prompt.split('<item key="interrupted_attempt" cache_policy="volatile">\n', 1)[1]
        assert account.startswith("A previous attempt at replying to the current message was interrupted")
        assert "what that attempt did is unknown" in account
        assert "do not report any unconfirmed action as succeeded unless verified" in account
        assert _sent_bodies(restarted)[-1] == "The complete report."
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_each_tool_call_of_a_reply_is_recorded_on_its_span_before_it_runs(tmp_path: Path) -> None:
    """A tool call the model makes is on the reply's records before the tool runs, whatever the reply shows."""
    bot = await _streaming_bot(tmp_path)
    bridge = tool_policy(HookRegistry.empty())
    seen_before_run: list[tuple[ToolTraceEntry, ...]] = []

    async def counter() -> str:
        reply = await _reply(bot)
        seen_before_run.append(await bot._reply_runtime._span_tool_calls((reply.last_span_id,)))
        return "1"

    async def answer(*_args: object, **_kwargs: object) -> str:
        await bridge("counter", counter, {})
        return "Counted."

    assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=answer)) == Owned()

    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    ((started,),) = seen_before_run
    assert (started.type, started.tool_name) == ("tool_call_started", "counter")
    (finished,) = await bot._reply_runtime._span_tool_calls((reply.last_span_id,))
    assert (finished.type, finished.tool_name, finished.result_preview) == ("tool_call_completed", "counter", "1")


async def test_a_failed_tool_call_is_recorded_failed_whether_it_raised_or_answered_its_failure(tmp_path: Path) -> None:
    """A restart's account of the reply's calls says which failed: a call that raised, and one that answered failed."""
    bot = await _streaming_bot(tmp_path)
    bridge = tool_policy(HookRegistry.empty())

    async def fetch(url: str) -> str:
        msg = f"HTTP 500 from {url}"
        raise RuntimeError(msg)

    async def schedule() -> ToolOutcome:
        return ToolOutcome(content="Scheduled call `nightly` did not run: it was cancelled.", is_error=True)

    async def answer(*_args: object, **_kwargs: object) -> str:
        with suppress(RuntimeError):
            await bridge("fetch", fetch, {"url": "https://example.com"})
        await bridge("schedule", schedule, {})
        return "Tried."

    assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=answer)) == Owned()

    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    recorded = await bot._reply_runtime._span_tool_calls((reply.last_span_id,))
    account = render_stopped_attempt(partial_text="", completed_tools=recorded, interrupted_tools=())
    assert account.splitlines()[0] == "(turn stopped before completion; 2 tool call(s) had failed)"
    assert account.splitlines()[-2:] == [
        '- The `fetch` tool failed with input preview "url=https://example.com" '
        'and error preview "RuntimeError: HTTP 500 from https://example.com".',
        '- The `schedule` tool failed with error preview "Scheduled call `nightly` did not run: it was cancelled.".',
    ]


async def test_a_tool_call_that_returned_media_is_recorded_as_the_text_it_answered(tmp_path: Path) -> None:
    """A restart's account of a call that returned media shows the text the model read, as for any other call."""
    bot = await _streaming_bot(tmp_path)
    bridge = tool_policy(HookRegistry.empty())
    picture = "https://example.com/cat.png"

    async def draw(prompt: str) -> ToolValue:
        return ToolValue(content=f"Drew a {prompt}.", images=(Image(url=picture, mime_type="image/png"),))

    async def answer(*_args: object, **_kwargs: object) -> str:
        await bridge("draw", draw, {"prompt": "cat"})
        return "Drawn."

    assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=answer)) == Owned()

    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    recorded = await bot._reply_runtime._span_tool_calls((reply.last_span_id,))
    account = render_stopped_attempt(partial_text="", completed_tools=recorded, interrupted_tools=())
    assert account.splitlines()[-1] == (
        '- The `draw` tool finished with input preview "prompt=cat" and output preview "Drew a cat.".'
    )


async def test_a_tool_result_stands_when_recording_its_finish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A journal failure after the tool ran never replaces its result; the call stays recorded as started."""
    bot = await _streaming_bot(tmp_path)
    bridge = tool_policy(HookRegistry.empty())
    runtime = bot._reply_runtime

    async def failing_finish(*_args: object, **_kwargs: object) -> None:
        msg = "journal unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(ReplyStore, "record_tool_call", failing_finish)
    results: list[object] = []

    async def answer(*_args: object, **_kwargs: object) -> str:
        results.append(await bridge("counter", AsyncMock(return_value="1"), {}))
        return "Counted."

    assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=answer)) == Owned()

    assert results == ["1"]
    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    (recorded,) = await runtime._span_tool_calls((reply.last_span_id,))
    assert (recorded.type, recorded.tool_name) == ("tool_call_started", "counter")


async def test_a_replay_is_told_which_tool_calls_its_stopped_attempt_made_though_it_showed_none(
    tmp_path: Path,
) -> None:
    """Hidden or unstreamed tool calls still reach the replayed turn, so it does not repeat a finished one."""
    restarted, response = await _restarted_after_partial(tmp_path, None)
    stopped = await _reply(restarted)
    await restarted._reply_runtime.store.replies.record_tool_call(
        span_id=stopped.last_span_id,
        call_id="call-1",
        entry_json=reply_scope._entry_json(
            ToolTraceEntry(type="tool_call_completed", tool_name="counter", args_preview="{}", result_preview="1"),
        ),
        now_ns=1,
    )
    prompts: list[str] = []

    async def answer(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        prompts.append(html.unescape(str(ctx.model_prompt)))
        return "The complete report."

    try:
        await _answer(restarted, _plain_request(_target()), AsyncMock(side_effect=answer))

        (prompt,) = prompts
        account = prompt.split('<item key="interrupted_attempt" cache_policy="volatile">\n', 1)[1]
        assert account.startswith("Your previous attempt at replying to the current message was interrupted")
        assert 'The `counter` tool finished with input preview "{}" and output preview "1".' in account
        assert "what that attempt did is unknown" not in account
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_a_replay_that_fails_before_it_streams_keeps_what_the_restart_stopped(tmp_path: Path) -> None:
    """A continuation that fails before it shows anything ends the stopped text with its note, never redacting it."""
    restarted, response = await _restarted_after_partial(tmp_path)

    def failing(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        msg = "model unavailable"
        raise RuntimeError(msg)

    runner = unwrap_extracted_collaborator(restarted._response_runner)
    try:
        with (
            patch_response_runner_module(
                stream_agent_response=failing,
                should_use_streaming=AsyncMock(return_value=False),
                typing_indicator=_noop_typing,
            ),
            suppress(RuntimeError),
        ):
            await runner.generate_response(_plain_request(_target()))

        restarted.client.room_redact.assert_not_awaited()
        assert _sent_bodies(restarted)[-1] == f"Partial\n\n{_format_stream_error_note('model unavailable')}"
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_a_regeneration_rerun_after_a_restart_keeps_what_its_first_attempt_showed(tmp_path: Path) -> None:
    """A regeneration a restart stopped after it showed new text is never rolled back by its re-run, even a failed one."""
    old = await _streaming_bot(tmp_path)
    await _answer(old, _plain_request(_target()), AsyncMock(return_value="First answer."))
    await _admit_edit(old)
    response = await _blocked_stream(old, "New partial", _regeneration(answer_event_id="$sent1"))

    async def shown() -> None:
        while "New partial" not in _sent_bodies(old):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    await asyncio.wait_for(shown(), timeout=5)
    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    try:
        answered = await _answer(
            restarted,
            _regeneration(answer_event_id="$sent1"),
            AsyncMock(side_effect=RuntimeError("model down")),
        )
        assert answered == Owned()

        reply = await _reply(restarted)
        assert reply.state is rl.ReplyState.FAILED
        assert reply.event_id == "$sent1"
        assert not await restarted._reply_runtime.store.is_pending("$edit")
        assert "New partial" in render_body(decode_presentation(reply.presentation))[0]
        assert "First answer." not in render_body(decode_presentation(reply.presentation))[0]
        spans = await restarted._reply_runtime.store.replies.spans(reply.reply_id)
        assert [(span.kind, span.outcome) for span in spans] == [
            (rl.SpanKind.TURN, rl.SpanOutcome.COMPLETED),
            (rl.SpanKind.REGENERATION, rl.SpanOutcome.LOST),
            (rl.SpanKind.REGENERATION, rl.SpanOutcome.FAILED),
        ]
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_a_replay_ingress_will_not_answer_ends_the_reply_a_restart_left(tmp_path: Path) -> None:
    """Ingress settling the replayed source without a turn ends that reply interrupted, its Stop button redacted."""
    old = await _streaming_bot(tmp_path)

    async def shown_with_button() -> rl.Reply:
        while (reply := await _reply(old)).stop_button_event_id is None or "Partial" not in _sent_bodies(old):  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return reply

    with patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)):
        response = await _blocked_stream(old)
        left = await asyncio.wait_for(shown_with_button(), timeout=5)

    restarted = _bot(tmp_path)
    unique_room_send_responses(restarted.client)
    await restarted._take_over_replies()
    try:
        assert (await _reply(restarted)).state is rl.ReplyState.ACTIVE
        # As ingress settles a replay it rejects, such as one whose requester lost access.
        await restarted._journal_dispatcher.settle_intentionally_ignored_turn_sources(("$event",))

        async def noted() -> None:
            while _sent_bodies(restarted)[-1:] != ["Partial\n\n**[Response interrupted]**"]:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            while (await _reply(restarted)).redaction_pending:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

        await asyncio.wait_for(noted(), timeout=5)
        reply = await _reply(restarted)
        assert reply.state is rl.ReplyState.FAILED
        assert reply.stop_button_event_id is None
        assert reply.owed_write is None
        assert [call.args[1] for call in restarted.client.room_redact.await_args_list] == [left.stop_button_event_id]
    finally:
        response.cancel()
        with suppress(asyncio.CancelledError):
            await response


async def test_leaving_the_room_mid_stream_ends_the_reply_without_writing_to_it(tmp_path: Path) -> None:
    """The departure ends the reply gone and releases its span; the cancelled stream writes nothing more."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)

    await asyncio.wait_for(_wait_until_sent(bot, "Partial"), timeout=5)
    reply = await _reply(bot)
    assert reply.event_id is not None
    sends = len(bot.client.room_send.await_args_list)

    await admit_room_membership(bot.journal_principal(), _target().room_id, "leave", source=DepartureSource.LOCAL)
    await bot._reply_runtime.departed(_target().room_id)
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=5)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.RELEASED]
    assert len(bot.client.room_send.await_args_list) == sends
    assert bot._reply_runtime.spans.live_span_ids() == frozenset()


async def test_a_prompt_deleted_before_the_model_runs_removes_its_placeholder(tmp_path: Path) -> None:
    """A deletion the locked preparation finds ends the reply gone and removes its placeholder, running nothing."""
    bot = await _streaming_bot(tmp_path)
    await _pending_turn(bot)
    room_id = _target().room_id
    redaction = nio.Event.parse_event(
        {
            "event_id": "$redaction",
            "type": "m.room.redaction",
            "sender": "@user:localhost",
            "origin_server_ts": 2,
            "redacts": "$event",
            "content": {},
        },
    )
    assert isinstance(redaction, nio.RedactionEvent)

    checks = 0

    async def deleted_while_locking(_history: object) -> SourcePreparation:
        # The first check passes; the deletion lands before the refreshed history's check.
        nonlocal checks
        checks += 1
        if checks == 1:
            return SourcePreparation(surviving=("$event",))
        await bot.journal_principal().admit(
            _inbound_event(room_id, redaction, EventKind.REDACTION, EventClass.ACTIONABLE),
            projected_event(room_id, redaction),
        )
        return SourcePreparation(invalid=("$event",))

    model = AsyncMock(return_value="Unreachable.")
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        stream_agent_response=_model_stream(model),
        should_use_streaming=AsyncMock(return_value=True),
        typing_indicator=_noop_typing,
    ):
        await runner.generate_response(replace(_plain_request(_target()), prepare_source_turn=deleted_while_locking))

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert not reply.redaction_pending
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [reply.event_id]
    model.assert_not_awaited()


async def test_deleting_the_prompt_mid_stream_removes_its_reply(tmp_path: Path) -> None:
    """The tombstone ends the reply gone: its running span is cancelled and the event it showed is redacted."""
    bot = await _streaming_bot(tmp_path)
    response = await _blocked_stream(bot)

    await asyncio.wait_for(_wait_until_sent(bot, "Partial"), timeout=5)
    shown = await _reply(bot)
    assert shown.event_id is not None
    sends = len(bot.client.room_send.await_args_list)

    room = nio.MatrixRoom(_target().room_id, bot.matrix_id.full_id)
    redaction = nio.Event.parse_event(
        {
            "event_id": "$redaction",
            "type": "m.room.redaction",
            "sender": "@user:localhost",
            "origin_server_ts": 2,
            "redacts": "$event",
            "content": {},
        },
    )
    assert isinstance(redaction, nio.RedactionEvent)
    await bot.journal_principal().admit(
        _inbound_event(room.room_id, redaction, EventKind.REDACTION, EventClass.ACTIONABLE),
        projected_event(room.room_id, redaction),
    )
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch.object(runner.deps.logger, "error") as logged_error:
        await bot._on_redaction(room, redaction)
        # The callback stopped the span itself; nothing else would end the blocked stream.
        done, _pending = await asyncio.wait({response}, timeout=5)
    assert response in done
    # The span's task learned its span ended, so it does not report it as left running.
    assert "reply_span_left_unended" not in [call.args[0] for call in logged_error.call_args_list]

    async def redacted() -> None:
        while (await _reply(bot)).redaction_pending:  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    await asyncio.wait_for(redacted(), timeout=5)
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.GONE
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.CANCELLED]
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [shown.event_id]
    assert len(bot.client.room_send.await_args_list) == sends
    assert bot._reply_runtime.spans.live_span_ids() == frozenset()
    assert not await bot._reply_runtime.store.is_pending("$event")


async def test_the_stop_button_is_the_replys_and_leaves_with_its_active_state(tmp_path: Path) -> None:
    """The button is sent once on the reply's event, recorded on the reply, and redacted when the reply ends."""
    bot = await _streaming_bot(tmp_path)
    with patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)):
        await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    # A reply whose row resolves after the button was recorded redacts the button in a settlement task.
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    sends = bot.client.room_send.await_args_list
    buttons = [
        (f"$sent{index}", call.kwargs["content"])
        for index, call in enumerate(sends, start=1)
        if call.kwargs["message_type"] == "m.reaction"
    ]
    assert len(buttons) == 1
    button_id, button = buttons[0]
    assert button["m.relates_to"]["key"] == "🛑"
    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert button["m.relates_to"]["event_id"] == reply.event_id
    assert reply.stop_button_event_id is None
    assert reply.redaction_pending == ()
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [button_id]


async def test_a_stop_button_decided_after_its_reply_ended_is_never_sent(tmp_path: Path) -> None:
    """A presence check that outlasts a short answer leaves no button to send and then redact."""
    bot = await _streaming_bot(tmp_path)

    async def online_once_answered(*_args: object, **_kwargs: object) -> bool:
        # The answer's final edit goes out while the presence check runs.
        await _wait_until_sent(bot, "An answer.")
        return True

    with patch("mindroom.response_attempt.is_user_online", new=online_once_answered):
        await _answer(bot, _plain_request(_target()), AsyncMock(return_value="An answer."))
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert _sent_bodies(bot) == ["Thinking...", "An answer."]
    assert reply.stop_button_event_id is None
    assert reply.redaction_pending == ()
    bot.client.room_redact.assert_not_awaited()


async def test_a_stopped_regeneration_that_wrote_nothing_removes_its_button_as_it_ends(tmp_path: Path) -> None:
    """A Stop that restores the old answer without a write still removes the regeneration's Stop button at once."""
    bot = await _streaming_bot(tmp_path)
    await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer."))
    with patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)):
        response = await _blocked_stream(
            bot,
            first_chunk=None,
            request=_regeneration(answer_event_id="$sent1"),
        )

        async def button() -> str:
            while (shown := (await _reply(bot)).stop_button_event_id) is None:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            return shown

        button_id = await asyncio.wait_for(button(), timeout=5)
        await _pending_turn(bot, "$edit")
        assert await asyncio.wait_for(
            bot._user_stop_reconciler.finalize("$sent1", 7, room_id=_target().room_id),
            timeout=5,
        )
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(response, timeout=5)

    reply = await _reply(bot)
    assert reply.state is rl.ReplyState.COMPLETED
    assert await _span_outcomes(bot, reply) == [rl.SpanOutcome.COMPLETED, rl.SpanOutcome.RESTORED]
    assert reply.stop_button_event_id is None
    assert reply.redaction_pending == ()
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [button_id]


async def test_history_counts_a_reply_in_progress_only_while_its_span_runs(tmp_path: Path) -> None:
    """A reply whose span runs here is in progress; once it ends, it is not."""
    bot = await _streaming_bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    response = await _blocked_stream(bot)
    reply = await _reply(bot)
    assert await runner._active_response_event_ids(_target().room_id) == {reply.event_id}
    assert await runner._active_response_event_ids("!elsewhere:localhost") == set()

    response.cancel()
    with suppress(asyncio.CancelledError):
        await response
    assert await runner._active_response_event_ids(_target().room_id) == set()


async def test_a_regeneration_that_waits_for_earlier_writes_keeps_its_edit(tmp_path: Path) -> None:
    """An edit whose reply still owes a write waits for it: its sources stay pending, owned by that row's wake."""
    bot = await _streaming_bot(tmp_path)
    real_send = _FlakyHomeserver(failures=0).real

    async def refuse_answers(*args: object, **kwargs: object) -> object:
        content = args[2] if len(args) > 2 else kwargs.get("content")
        if isinstance(content, dict) and content.get("io.mindroom.stream_status") == "completed":
            return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "homeserver hiccup")
        return await real_send(*args, **kwargs)

    with patch("mindroom.delivery_gateway.send_frozen_outcome", new=refuse_answers):
        await _answer(bot, _plain_request(_target()), AsyncMock(return_value="The first answer."))
    reply = await _reply(bot)
    assert reply.event_id == "$sent1"
    assert await bot._reply_runtime.store.replies.has_unresolved_rows(reply.reply_id)

    model = AsyncMock(return_value="A fresh answer.")
    # The deferred claim owns the edit, so the edit regenerator leaves it pending for the retry.
    assert await _answer(bot, _regeneration(answer_event_id="$sent1"), model) == Owned()
    model.assert_not_awaited()
    assert await _span_outcomes(bot, await _reply(bot)) == [rl.SpanOutcome.COMPLETED]


@asynccontextmanager
async def _blocked_preparation(
    bot: AgentBot,
    *,
    on_cancel: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[tuple[asyncio.Task[SourceFate], AsyncMock]]:
    """Run one turn whose post-placeholder ``_prepare_claimed_request`` blocks until cancelled."""
    preparing = asyncio.Event()
    model = AsyncMock(return_value="Never.")

    async def hung_prepare(*_args: object, **_kwargs: object) -> object:
        preparing.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if on_cancel is not None:
                await on_cancel()
            raise
        raise AssertionError

    with patch.object(ResponseRunner, "_prepare_claimed_request", new=hung_prepare):
        response = asyncio.create_task(_answer(bot, _plain_request(_target()), model))
        try:
            await asyncio.wait_for(preparing.wait(), timeout=5)
            yield response, model
        finally:
            if not response.done():
                response.cancel()
                with suppress(asyncio.CancelledError):
                    await response


async def test_stop_during_post_placeholder_preparation_cancels_settles_and_unblocks_next_turn(
    tmp_path: Path,
) -> None:
    """A live Stop during post-placeholder preparation cancels it, settles the placeholder, and releases the lock."""
    bot = await _streaming_bot(tmp_path)
    unwinding = asyncio.Event()
    allow_unwind = asyncio.Event()
    unwind_interrupted = False

    async def slow_unwind() -> None:
        nonlocal unwind_interrupted
        unwinding.set()
        try:
            await allow_unwind.wait()
        except asyncio.CancelledError:
            unwind_interrupted = True
            raise

    async with _blocked_preparation(bot, on_cancel=slow_unwind) as (response, model):
        reply = await _reply(bot)
        assert reply.event_id == "$sent1"
        assert reply.current_span_id is not None

        stop = await _stop(bot, reply.event_id, 5)
        await asyncio.wait_for(unwinding.wait(), timeout=5)
        # A second Stop while preparation unwinds must not interrupt cleanup or settlement.
        assert bot._reply_runtime.spans.cancel(reply.current_span_id, cancel_source="user_stop") is True
        await asyncio.sleep(0)
        assert not response.done()

        allow_unwind.set()
        assert await asyncio.wait_for(response, timeout=5) == Owned()
        assert await asyncio.wait_for(stop, timeout=5) is True

    assert not unwind_interrupted
    model.assert_not_awaited()
    settled = await _reply(bot)
    assert settled.state is rl.ReplyState.CANCELLED
    assert await _span_outcomes(bot, settled) == [rl.SpanOutcome.CANCELLED]
    assert _sent_bodies(bot) == ["Thinking...", "**[Response cancelled by user]**"]

    # The conversation lock is released: a follow-up message in the same thread immediately runs and completes.
    await bot.journal_principal().admit(
        InboundEvent(
            event_id="$event2",
            room_id="!room:localhost",
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=2,
            source={},
        ),
    )
    assert (
        await asyncio.wait_for(
            _answer(bot, _plain_request(_target(), source_event_id="$event2"), AsyncMock(return_value="Follow-up.")),
            timeout=5,
        )
        == Owned()
    )
    assert _sent_bodies(bot)[-1] == "Follow-up."


async def test_stop_button_appears_during_post_placeholder_preparation_and_redacts_on_stop(
    tmp_path: Path,
) -> None:
    """An online requester sees the 🛑 Stop button on the placeholder during prep, and Stop cancels and redacts it."""
    bot = await _streaming_bot(tmp_path)
    with patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)):
        async with _blocked_preparation(bot) as (response, model):

            async def recorded_button() -> tuple[str, str]:
                while (current := await _reply(bot)).stop_button_event_id is None:  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
                assert current.event_id is not None
                return current.event_id, current.stop_button_event_id

            placeholder_id, button_id = await asyncio.wait_for(recorded_button(), timeout=5)
            buttons = [
                (f"$sent{index}", call.kwargs["content"])
                for index, call in enumerate(bot.client.room_send.await_args_list, start=1)
                if call.kwargs["message_type"] == "m.reaction"
            ]
            assert len(buttons) == 1
            assert buttons[0][0] == button_id
            assert buttons[0][1]["m.relates_to"]["key"] == "🛑"
            assert buttons[0][1]["m.relates_to"]["event_id"] == placeholder_id

            stop = await _stop(bot, placeholder_id, 5)
            assert await asyncio.wait_for(response, timeout=5) == Owned()
            assert await asyncio.wait_for(stop, timeout=5) is True

    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
    model.assert_not_awaited()
    settled = await _reply(bot)
    assert settled.state is rl.ReplyState.CANCELLED
    assert settled.stop_button_event_id is None
    assert settled.redaction_pending == ()
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [button_id]


async def test_stop_button_retries_during_generation_after_offline_preparation_check(
    tmp_path: Path,
) -> None:
    """An offline preparation check does not suppress showing the Stop button once generation starts."""
    bot = await _streaming_bot(tmp_path)
    original_prepare = ResponseRunner._prepare_claimed_request
    first_check_done = asyncio.Event()
    checks = 0

    async def online_after_preparation(*_args: object, **_kwargs: object) -> bool:
        nonlocal checks
        checks += 1
        if checks == 1:
            first_check_done.set()
            return False
        return True

    async def prepare_after_first_check(self: ResponseRunner, *args: object, **kwargs: object) -> object:
        await asyncio.wait_for(first_check_done.wait(), timeout=5)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
        return await original_prepare(self, *args, **kwargs)

    shown_during_generation: str | None = None

    async def answer_after_button(*_args: object, **_kwargs: object) -> str:
        nonlocal shown_during_generation

        async def recorded_button() -> str:
            while (current := await _reply(bot)).stop_button_event_id is None:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            return current.stop_button_event_id

        shown_during_generation = await asyncio.wait_for(recorded_button(), timeout=5)
        return "An answer."

    with (
        patch("mindroom.response_attempt.is_user_online", new=online_after_preparation),
        patch.object(ResponseRunner, "_prepare_claimed_request", new=prepare_after_first_check),
    ):
        assert await _answer(bot, _plain_request(_target()), AsyncMock(side_effect=answer_after_button)) == Owned()

    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
    assert checks == 2
    assert shown_during_generation is not None
    buttons = [
        (f"$sent{index}", call.kwargs["content"])
        for index, call in enumerate(bot.client.room_send.await_args_list, start=1)
        if call.kwargs["message_type"] == "m.reaction"
    ]
    assert len(buttons) == 1
    assert buttons[0][0] == shown_during_generation
    assert buttons[0][1]["m.relates_to"]["key"] == "🛑"
    settled = await _reply(bot)
    assert settled.state is rl.ReplyState.COMPLETED
    assert buttons[0][1]["m.relates_to"]["event_id"] == settled.event_id
    assert settled.stop_button_event_id is None
    assert settled.redaction_pending == ()
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [shown_during_generation]


async def test_terminal_driving_edit_redaction_during_preparation_settles_without_cancelled_lifecycle(
    tmp_path: Path,
) -> None:
    """Redacting a driving edit between admission and post-placeholder source check ends the span without cancel settlement."""
    bot = await _streaming_bot(tmp_path)
    assert await _answer(bot, _plain_request(_target()), AsyncMock(return_value="First answer.")) == Owned()
    room_id = _target().room_id
    await bot.journal_principal().admit(
        InboundEvent(
            event_id="$edit",
            room_id=room_id,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=2,
            source={},
        ),
    )
    redaction = nio.Event.parse_event(
        {
            "event_id": "$redaction_edit",
            "type": "m.room.redaction",
            "sender": "@user:localhost",
            "origin_server_ts": 3,
            "redacts": "$edit",
            "content": {},
        },
    )
    assert isinstance(redaction, nio.RedactionEvent)

    checks = 0
    button_id: str | None = None

    async def edit_redacted_after_claim(_history: object) -> SourcePreparation:
        nonlocal checks, button_id
        checks += 1
        if checks == 1:
            return SourcePreparation(surviving=("$edit",))
        while (shown := (await _reply(bot)).stop_button_event_id) is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        button_id = shown
        await bot.journal_principal().admit(
            _inbound_event(room_id, redaction, EventKind.REDACTION, EventClass.ACTIONABLE),
            projected_event(room_id, redaction),
        )
        return SourcePreparation(invalid=("$edit",))

    model = AsyncMock(return_value="Unreachable.")
    request = replace(
        _regeneration(answer_event_id="$sent1", edit_event_id="$edit"),
        prepare_source_turn=edit_redacted_after_claim,
    )
    with (
        patch("mindroom.response_attempt.is_user_online", new=AsyncMock(return_value=True)),
        patch.object(ResponseLifecycle, "finalize", new=AsyncMock()) as lifecycle_finalize,
    ):
        assert await _answer(bot, request, model) == Owned()

    assert button_id is not None
    model.assert_not_awaited()
    lifecycle_finalize.assert_not_awaited()
    settled = await _reply(bot)
    assert settled.state is rl.ReplyState.COMPLETED
    assert settled.current_span_id is None
    assert settled.stop_button_event_id is None
    assert settled.redaction_pending == ()
    assert await _span_outcomes(bot, settled) == [rl.SpanOutcome.COMPLETED, rl.SpanOutcome.RESTORED]
    assert not await bot._reply_runtime.store.is_pending("$edit")
    assert [call.args[1] for call in bot.client.room_redact.await_args_list] == [button_id]


async def test_untagged_span_cancel_during_preparation_exits_cleanly_without_unended_span(tmp_path: Path) -> None:
    """An untagged span cancel during preparation settles without logging ``reply_span_left_unended`` or leaking."""
    bot = await _streaming_bot(tmp_path)
    with capture_logs() as logs:
        async with _blocked_preparation(bot) as (response, model):
            span_id = (await _reply(bot)).current_span_id
            assert span_id is not None
            assert bot._reply_runtime.spans.cancel(span_id, cancel_source=None) is True
            assert await asyncio.wait_for(response, timeout=5) == Owned()

    model.assert_not_awaited()
    assert (await _reply(bot)).current_span_id is None
    assert not any(entry.get("event") == "reply_span_left_unended" for entry in logs)


async def test_outer_cancellation_during_preparation_unwinds_and_reraises(tmp_path: Path) -> None:
    """Cancelling the outer turn task during preparation forwards cancel to the child, unwinds it, and re-raises."""
    bot = await _streaming_bot(tmp_path)
    unwound = asyncio.Event()

    async def mark_unwound() -> None:
        await asyncio.sleep(0)
        unwound.set()

    async with _blocked_preparation(bot, on_cancel=mark_unwound) as (response, _model):
        response.cancel("sync_restart")
        with pytest.raises(asyncio.CancelledError, match="sync_restart"):
            await asyncio.wait_for(response, timeout=5)

    assert unwound.is_set()
    assert (await _reply(bot)).current_span_id is None
