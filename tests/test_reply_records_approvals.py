"""Approval pauses, resumes, and their failures write the reply through durable records."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom import interactive
from mindroom import reply_lifecycle as rl
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.approval.failure import read_final
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.cancellation import request_task_cancel
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal import approval_signals
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.event_journal.approval_signals import PausedReply
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.replies import ReplyStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.storage import new_scope_session, read_scope_state
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL
from mindroom.llm.events import ReportedCall, ToolStarted
from mindroom.llm.runs import RunRequirement, ToolExecution
from mindroom.matrix.client_delivery import MatrixDeliveryFailure, MatrixDeliveryFailureKind
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.projected_events import projected_event
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_KEY,
    STREAM_STATUS_STREAMING,
)
from mindroom.memory.contracts import MemoryExposure
from mindroom.reply_lifecycle import ApprovalFailureKind, NoteKind
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import (
    Presentation,
    Segment,
    after_restart,
    continued_by,
    decode_presentation,
    encode_presentation,
    note_segment,
    render_body,
    with_answer,
    with_trailing_note,
)
from mindroom.reply_scope import current_span, recorded_pending_tool_calls
from mindroom.response_sources import ResponseSources, Unclaimed, UnclaimedReason
from mindroom.response_turn import CompletedApprovalRun, PausedAnswer, PausedAttempt, ResponsePausedForApproval
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY
from mindroom.streaming import _StreamingResponse
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    StructuredStreamChunk,
    ToolTraceEntry,
    message_tool_trace,
    serialize_tool_trace,
)
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE
from mindroom.turn_record import SourceDisposition
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY
from tests.agent_tool_helpers import tool_policy
from tests.approval_continuation_helpers import dispatch_approval
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.history_helpers import seed_pending_idle_compaction
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request, _target
from tests.streaming_metadata_helpers import stream_status, visible_content
from tests.support.approvals import initialize_approval_store_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_reply_records_turns import (
    _admit_edit,
    _answer,
    _coalesced_turn,
    _FlakyHomeserver,
    _model_stream,
    _pending_turn,
    _regeneration,
    _reply,
    _sent_bodies,
    _stop,
    _streaming_bot,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.backend import Transaction
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.hooks.context import ToolBeforeCallContext
    from mindroom.message_target import MessageTarget
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.streaming import ProgressPublisher
    from tests.runtime_fakes import ReadyRuntime

pytestmark = pytest.mark.asyncio
_YES_OPTION = '{"emoji":"✅","label":"Yes","value":"yes"}'

_CARD_PUBLICATION_FAILED = ApprovalFailure(ApprovalFailureKind.ERROR, "Card publication failed")


def _paused(run_id: str = "run-1", text: str = "Reading document") -> PausedAttempt:
    return PausedAttempt(
        session_id=_target().session_id,
        run_id=run_id,
        requirements=(
            RunRequirement(
                ToolExecution(
                    tool_call_id=f"call-{run_id}",
                    tool_name="read_document",
                    requires_confirmation=True,
                    approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
                ),
            ),
        ),
        response_text=text,
        toolkit_owners={("general", "read_document"): "test_toolkit"},
    )


def _pausing_stream(paused: PausedAttempt) -> Callable[..., AsyncIterator[str]]:
    """Return a turn stream that shows the paused run's text, as its run streamed it, then pauses for approval."""

    def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        async def chunks() -> AsyncIterator[str]:
            yield paused.response_text
            raise ResponsePausedForApproval(paused)

        return chunks()

    return stream


def _configure_approval_test_transport(bot: AgentBot, cards: list[MatrixDelivery] | None = None) -> None:
    """Attach the router's mock card transport to a real approval runtime."""
    # Tool markers are not what these tests are about.
    bot.config.defaults.show_tool_calls = False

    async def prepare_event(_room: str, _thread: str | None, content: dict, _sender_entity: str) -> dict:
        return content

    async def send_card(delivery: MatrixDelivery) -> str:
        if cards is not None:
            cards.append(delivery)
        return "$approval-card"

    initialize_approval_store_for_test(
        bot.runtime_paths,
        prepare_approval_event=prepare_event,
        send_approval_delivery=send_card,
        resolve_approval_delivery=AsyncMock(return_value=None),
        cards=bot._journal_store.principal("router@shared"),
        sender_bot=lambda _entity_name, _room_id: object(),
        sender_device_id=AsyncMock(return_value="DEVICE"),
    )


@asynccontextmanager
async def _approval_bot(
    tmp_path: Path,
    *,
    requires_human: bool,
    cards: list[MatrixDelivery] | None = None,
) -> AsyncIterator[AgentBot]:
    """Start a bot whose approval cards the router posts; ``cards`` collects every card delivery it sends."""
    bot = await _streaming_bot(tmp_path)
    _configure_approval_test_transport(bot, cards)
    try:
        with patch(
            "mindroom.approval.response.evaluate_tool_approval",
            AsyncMock(return_value=(requires_human, 60.0)),
        ):
            yield bot
    finally:
        await shutdown_approval_runtime()


async def _respond(
    bot: AgentBot,
    *,
    resume: AsyncMock | None = None,
    request: ResponseRequest | None = None,
) -> None:
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request = request or _plain_request(_target())
    session_id = request.response_envelope.target.session_id
    with (
        patch_response_runner_module(
            stream_agent_response=_pausing_stream(replace(_paused(), session_id=session_id)),
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ),
        patch.object(type(runner.approvals), "_continue_entity_call", resume or AsyncMock()),
    ):
        await runner.generate_response(request)


def _resume_until_cancelled(resuming: asyncio.Event) -> AsyncMock:
    """Return an approval resume that sets ``resuming``, then runs until it is cancelled."""

    async def resume(*_args: object, **_kwargs: object) -> CompletedApprovalRun:
        resuming.set()
        await asyncio.Event().wait()
        return CompletedApprovalRun("Never answered.", {})

    return AsyncMock(side_effect=resume)


@contextmanager
def _journal_wakes(bot: AgentBot) -> Iterator[list[tuple[str, ...]]]:
    """Collect the sources the reply records hand back to the journal, which these tests do not run."""
    wakes: list[tuple[str, ...]] = []
    replies = unwrap_extracted_collaborator(bot._response_runner).deps.replies
    assert replies is not None
    with patch.object(replies, "retry_sources", side_effect=lambda _room_id, sources: wakes.append(sources)):
        yield wakes


async def _run_approval_wakes(bot: AgentBot, wakes: list[tuple[str, ...]]) -> None:
    """Do what the journal's worker does with a woken approval source: hand it to its continuation."""
    runner = unwrap_extracted_collaborator(bot._response_runner)
    while wakes:
        assert await runner.handoff_approval_source(wakes.pop(0)[0]) is False
        await runner.inbox.wait_for_source_owned_inbox_responses()


async def _span_kinds(bot: AgentBot) -> list[tuple[rl.SpanKind, rl.SpanOutcome | None]]:
    reply = await _reply(bot)
    return [(span.kind, span.outcome) for span in await bot._reply_runtime.store.replies.spans(reply.reply_id)]


async def test_an_approved_resume_completes_the_reply_it_paused(tmp_path: Path) -> None:
    """The pause and the resume are spans of one reply; the resume's answer ends it."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        await _respond(bot, resume=AsyncMock(return_value=CompletedApprovalRun("Approved answer.", {})))

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.COMPLETED
        assert reply.approval_id is None
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.COMPLETED),
        ]
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert not await bot._reply_runtime.store.is_pending("$event")
        assert _sent_bodies(bot) == ["Thinking...", "Reading document", "Approved answer."]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("limit", "ending"),
    [
        pytest.param(1, "Stopped after reaching the model-call limit.", id="resumed-run"),
        pytest.param(2, "Stopped after reaching the model-call limit.", id="model-switch"),
        pytest.param(3, "Stopped after reaching the model-call limit.", id="fresh-attempt"),
        pytest.param(4, "Tool approval continuation completed", id="no-limit-reached"),
    ],
)
async def test_an_approved_reply_that_shows_nothing_completes_with_a_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    limit: int,
    ending: str,
) -> None:
    """A resumed turn with hidden tool calls and no prose ends the paused reply with the notice that says why.

    The limit ends the resumed run itself, stops the attempt its model switch asks for, or ends that attempt; the
    last case lets that attempt answer nothing.
    """
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        agent = bot.config.agents[bot.agent_name]
        agent.tools = ["calculator", "thread_model", "sleep"]
        agent.max_model_calls_per_turn = limit
        bot.config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
        bot.config.background_tool_jobs.enabled = False
        bot.config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
        )
        model = ScriptedModel(
            [
                calls(tool_call("calculate", "add", action="add", a=2, b=3)),
                calls(
                    tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall"),
                ),
                calls(tool_call("sleep", "wait", seconds=0)),
                answer(""),
            ],
        )
        install_model_providers(monkeypatch, {"default": model, "alternate": model})
        with patch_response_runner_module(should_use_streaming=AsyncMock(return_value=streaming)):
            await bot._response_runner.generate_response(_plain_request(_target(thread_id="$thread")))

        assert len(model.requests) == limit
        assert (await _reply(bot)).state is rl.ReplyState.COMPLETED
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.COMPLETED),
        ]
        assert _sent_bodies(bot)[-1] == ending


@pytest.mark.parametrize("ending", ["approved", "failed"])
async def test_a_coalesced_turn_s_approval_ends_the_reply_it_paused(tmp_path: Path, ending: str) -> None:
    """A coalesced turn's approval finds the answer or the note its reply ends with, as a single message's does."""
    async with _approval_bot(tmp_path, requires_human=ending == "failed") as bot:
        # A pause waiting for a human never resumes here, so only the approved turn's resume runs.
        resume = AsyncMock(return_value=CompletedApprovalRun("Approved answer.", {}))
        await _respond(bot, resume=resume, request=await _coalesced_turn(bot))
        if ending == "failed":
            runner = unwrap_extracted_collaborator(bot._response_runner)
            continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event2")
            assert continuation is not None
            failing = await runner.approvals._request_failure(continuation, _CARD_PUBLICATION_FAILED)
            assert failing is not None
            assert await runner.approvals._settle(failing, _CARD_PUBLICATION_FAILED)

        reply = await _reply(bot)
        assert reply.state is (rl.ReplyState.COMPLETED if ending == "approved" else rl.ReplyState.FAILED)
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event2") is None
        assert not await bot._reply_runtime.store.is_pending("$event2")
        assert _sent_bodies(bot)[-1] == (
            "Approved answer." if ending == "approved" else "Reading document\n\nCard publication failed"
        )


async def test_a_finished_approval_records_its_turn_answered(tmp_path: Path) -> None:
    """Finishing the continuation settles the turn's sources through the reply path, which records the turn answered."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        await _pending_turn(bot)
        await _respond(bot, resume=AsyncMock(return_value=CompletedApprovalRun("Approved answer.", {})))

        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        record = await bot._turn_store.get_turn_record("$event")
        assert record is not None
        assert record.completed
        assert await bot._turn_store.is_handled(_target().room_id, "$event")


async def test_a_pause_waiting_for_a_human_leaves_the_reply_paused(tmp_path: Path) -> None:
    """A pause row shows the waiting answer; the reply waits for its approval."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)

        reply = await _reply(bot)
        continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert continuation is not None
        assert continuation.state == "waiting"
        assert reply.state is rl.ReplyState.PAUSED
        assert reply.approval_id == continuation.approval_id
        assert reply.confirmed_seq == reply.reply_sequence
        assert await _span_kinds(bot) == [(rl.SpanKind.TURN, rl.SpanOutcome.PAUSED)]
        assert _sent_bodies(bot) == ["Thinking...", "Reading document"]


async def test_a_collected_approval_pause_carries_and_clears_idle_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The substantive pause write is the first reply that can show a pending idle compaction."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        bot.config.agents[bot.agent_name].tools = ["calculator"]
        bot.config.background_tool_jobs.enabled = False
        bot.config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
        )
        model = ScriptedModel([calls(tool_call("calculate", "add", action="add", a=2, b=3), content="Adding them.")])
        install_model_providers(monkeypatch, {"default": model})
        target = _target()
        scope = HistoryScope("agent", bot.agent_name)
        storage = bot._conversation_state_writer.create_storage(None, scope=scope)
        pending = seed_pending_idle_compaction(storage, new_scope_session(session_id=target.session_id, scope=scope))

        with patch_response_runner_module(should_use_streaming=AsyncMock(return_value=False)):
            await bot._response_runner.generate_response(_plain_request(target))

        assert (await _reply(bot)).state is rl.ReplyState.PAUSED
        [pause] = [
            send.kwargs["content"]
            for send in bot.client.room_send.await_args_list
            if send.kwargs["content"].get(STREAM_STATUS_KEY) == STREAM_STATUS_APPROVAL_PENDING
        ]
        [entry] = pause.get("m.new_content", pause)[COMPACTIONS_CONTENT_KEY]
        assert (entry["id"], entry["mode"]) == (pending.id, "idle")
        assert read_scope_state(storage.load_session(target.session_id)).pending_idle_compaction is None


async def test_a_handoff_that_fails_after_its_pause_committed_writes_nothing_behind_the_reply(tmp_path: Path) -> None:
    """Once the pause committed, the reply is its approval's: no direct failure edit replaces what it shows."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        runner = unwrap_extracted_collaborator(bot._response_runner)
        with (
            patch.object(
                runner.approvals,
                "_publish_generation",
                AsyncMock(side_effect=RuntimeError("cards unavailable")),
            ),
            patch.object(type(runner.approvals), "_failed_approval_handoff", AsyncMock(return_value=None)),
        ):
            await _respond(bot)

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.PAUSED
        assert _sent_bodies(bot) == ["Thinking...", "Reading document"]


@pytest.mark.parametrize("legacy_watch", [False, True], ids=["ordinary", "legacy-watch"])
async def test_stop_on_a_paused_reply_cancels_it_through_its_approval(tmp_path: Path, *, legacy_watch: bool) -> None:
    """A Stop fences the approval with the turn's durable Stop; the settlement shows the note and ends the reply.

    Its card ends saying the reply was stopped.
    """
    cards: list[MatrixDelivery] = []
    async with _approval_bot(tmp_path, requires_human=True, cards=cards) as bot:
        await _respond(bot)
        if legacy_watch:
            paused = await _reply(bot)
            assert paused.current_span_id is None
            assert "turn_restrictions" not in json.loads(paused.presentation)
            continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
            assert continuation is not None

            def write_legacy_context(tx: Transaction) -> None:
                key = (continuation.approval_id,)
                row = tx.fetchone("SELECT context_json FROM approval_continuations WHERE approval_id = ?", key)
                assert row is not None
                saved = json.loads(row["context_json"])
                del saved["origin"]["restrictions"]
                saved["hook_source"] = "event_source:slack"
                tx.execute(
                    "UPDATE approval_continuations SET context_json = ? WHERE approval_id = ?",
                    (json.dumps(saved), *key),
                )

            await bot._journal_store.backend.write(write_legacy_context)
        assert current_span() is None
        with _journal_wakes(bot) as wakes:
            stop = await _stop(bot, "$sent1", 5)
            assert await asyncio.wait_for(stop, timeout=5)
        # The Stop fenced the approval and woke its source; its settlement expires the cards.
        assert wakes == [("$event",)]
        await _run_approval_wakes(bot, wakes)

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.CANCELLED
        assert not reply.unapplied_stop
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        # The Stop keeps what the reply showed and adds its note, as on any reply.
        assert _sent_bodies(bot)[-1] == "Reading document\n\n**[Response cancelled by user]**"
        if legacy_watch:
            edit = bot.client.room_send.await_args.kwargs["content"]
            assert edit["m.relates_to"]["rel_type"] == "m.replace"
            expected = {"denied": sorted((AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY))}
            assert edit[TURN_RESTRICTIONS_KEY] == edit["m.new_content"][TURN_RESTRICTIONS_KEY] == expected
    [ended] = [card for card in cards if card.stage is DeliveryStage.FINAL]
    assert ended.payload["status"] == "expired"
    assert ended.payload["resolution_reason"] == "Tool approval request ended because the reply was stopped."


@pytest.mark.parametrize("edit", [True, False])
async def test_goal_approval_stop_survives_note_replay(tmp_path: Path, *, edit: bool) -> None:
    """The cancellation note can commit before the journal retries the continuation's finish."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        request = replace(_plain_request(_target()), prompt="/goal reveiw", disposition=SourceDisposition.GOAL)
        await _respond(bot, request=request)
        principal = bot.journal_principal()
        original = await principal.goals.get(request.room_id, None)
        assert original
        await principal.replies.stop(original.bound_reply_id, receipt_order=5, now_ns=100, superseded_by_edit=edit)
        with patch.object(bot._reply_runtime, "finish_approval", AsyncMock(return_value=False)):
            await _run_approval_wakes(bot, [("$event",)])
        assert "Response cancelled" in _sent_bodies(bot)[-1]
        assert not (await _reply(bot)).unapplied_stop
        assert await principal.approvals.approval_continuation_for_source("$event")
        await _run_approval_wakes(bot, [("$event",)])
        assert not await principal.approvals.approval_continuation_for_source("$event")
        saved = await principal.goals.get(request.room_id, None)
        assert saved
        if not edit:
            assert saved.reason == "stopped_by_user"
            return
        assert saved == original
        await _admit_edit(bot)
        corrected = replace(
            _regeneration(answer_event_id="$sent1"),
            prompt="/goal review",
            disposition=SourceDisposition.GOAL,
            matrix_run_metadata={MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY: {"$event": [2, "$edit"]}},
        )
        await _answer(bot, corrected, AsyncMock(return_value="Reviewing."))
        updated = await principal.goals.get(request.room_id, None)
        assert updated
        assert updated.goal_id != original.goal_id
        assert updated.objective == "review"


async def test_a_pending_approval_keeps_its_conversation_busy_until_it_ends(tmp_path: Path) -> None:
    """Later messages of the conversation wait while the approval is pending, as behind a running reply."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        target = _target()
        runner = bot._response_runner
        assert runner.lifecycle_coordinator.approval_holds(target.room_id, target.resolved_thread_id)
        assert target.resolved_thread_id in runner.lifecycle_coordinator.active_thread_ids_for_room(target.room_id)
        idle = asyncio.create_task(
            runner.lifecycle_coordinator.wait_for_thread_idle(target.room_id, target.resolved_thread_id),
        )
        await asyncio.sleep(0)
        assert not idle.done()
        with _journal_wakes(bot) as wakes:
            assert await asyncio.wait_for(await _stop(bot, "$sent1", 5), timeout=5)
        await _run_approval_wakes(bot, wakes)
        # The approval's end lets the conversation answer what waited.
        assert not runner.lifecycle_coordinator.approval_holds(target.room_id, target.resolved_thread_id)
        await asyncio.wait_for(idle, timeout=5)


async def _send_message(bot: AgentBot, event_id: str, body: str, *, thread_id: str | None = None) -> None:
    """Hand a message from the requester to the bot, as ingress does once the journal admitted it."""
    room = nio.MatrixRoom(_target().room_id, bot.matrix_id.full_id)
    room.add_member("@user:localhost", "User", None)
    content: dict[str, object] = {"body": body, "msgtype": "m.text"}
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    message = nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": 3,
            "room_id": room.room_id,
            "type": "m.room.message",
        },
    )
    await bot.journal_principal().admit(
        InboundEvent(
            event_id=event_id,
            room_id=room.room_id,
            thread_id=thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=3,
            source={},
        ),
    )
    await bot._turn_ingress.handle_text_event(room, message)
    await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._turn_ingress.deps.runtime)


def _reactions(bot: AgentBot) -> list[dict[str, str]]:
    return [
        call.kwargs["content"]["m.relates_to"]
        for call in bot.client.room_send.await_args_list
        if call.kwargs["message_type"] == "m.reaction"
    ]


async def _wait_until_sent(bot: AgentBot, body: str) -> None:
    async def sent() -> None:
        while body not in _sent_bodies(bot):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    await asyncio.wait_for(sent(), timeout=5)


async def test_a_message_sent_while_an_approval_waits_is_answered_once_after_it_ends(tmp_path: Path) -> None:
    """A follow-up to a conversation an approval holds gets ⏳, starts no turn of its own, and is answered after the decision.

    A turn started beside the paused one would not see the paused request answered and could ask for the same tool again.
    """
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        # The paused reply answers in room mode, so a later top-level message is part of its conversation.
        bot.config.agents["general"].thread_mode = "room"
        await _respond(bot)

        async def answer(*_args: object, **_kwargs: object) -> str:
            # A turn that runs while the approval waits cannot see the paused run, so it repeats the gated call.
            if await bot.journal_principal().approvals.approval_continuation_for_source("$event") is not None:
                raise ResponsePausedForApproval(_paused("run-2"))
            return "Follow-up answer."

        model = AsyncMock(side_effect=answer)
        with patch_response_runner_module(
            stream_agent_response=_model_stream(model),
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            await _send_message(bot, "$followup", "thanks")

            assert _reactions(bot) == [{"rel_type": "m.annotation", "event_id": "$followup", "key": "⏳"}]
            # The follow-up waits behind the approval: no second turn runs beside the paused one.
            runner = unwrap_extracted_collaborator(bot._response_runner)
            assert runner.lifecycle_coordinator._conversation_for(_target()).has_pending_human_messages()
            model.assert_not_awaited()
            assert runner.lifecycle_coordinator.approval_holds(_target().room_id, _target().resolved_thread_id)

            with _journal_wakes(bot) as wakes:
                assert await asyncio.wait_for(await _stop(bot, "$sent1", 5), timeout=5)
            await _run_approval_wakes(bot, wakes)
            # A follow-up turn that ran beside the paused reply would now show a second card for the same call.
            assert await bot._journal_store.principal("router@shared").approvals.pending_approval_room_ids() == ()
            await _wait_until_sent(bot, "Follow-up answer.")

        model.assert_awaited_once()
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$followup") is None
        assert not await bot._reply_runtime.store.is_pending("$followup")


async def test_a_message_in_another_conversation_is_answered_while_an_approval_waits(tmp_path: Path) -> None:
    """A pending approval holds only its own conversation.

    A message that starts another conversation is answered at once, even while a follow-up waits in the held one.
    """
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        # In thread mode the paused request roots its own thread, and a later top-level message starts another one.
        paused = _target(thread_id="$event")
        await _respond(bot, request=_plain_request(paused))
        model = AsyncMock(return_value="Other answer.")
        with patch_response_runner_module(
            stream_agent_response=_model_stream(model),
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            await _send_message(bot, "$followup", "thanks", thread_id="$event")
            await _send_message(bot, "$other", "something else")
            await _wait_until_sent(bot, "Other answer.")

        # Only the other conversation's message ran; the follow-up still waits with ⏳.
        model.assert_awaited_once()
        assert _reactions(bot) == [{"rel_type": "m.annotation", "event_id": "$followup", "key": "⏳"}]
        assert not await bot._reply_runtime.store.is_pending("$other")
        # The approval still waits and still holds its own conversation.
        assert bot._response_runner.lifecycle_coordinator.approval_holds(paused.room_id, paused.resolved_thread_id)
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is not None


async def test_a_restart_keeps_the_conversation_of_a_pending_approval_busy(tmp_path: Path) -> None:
    """A restarted bot holds pending approvals before replay but doesn't publish them as Working."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        target = _target()
        assert target.resolved_thread_id not in bot.active_working_thread_ids_for_room(target.room_id)
        # A restart replaces the bot inside the runtime that owns the journal.
        restarted = make_test_agent_bot(bot.agent_user, orchestrator=cast("ReadyRuntime", bot.orchestrator))
        coordinator = restarted._response_runner.lifecycle_coordinator
        assert not coordinator.approval_holds(target.room_id, target.resolved_thread_id)
        await restarted._take_over_replies()
        assert coordinator.approval_holds(target.room_id, target.resolved_thread_id)
        assert coordinator.continued_replies == {"$event": None}
        assert target.resolved_thread_id in restarted.active_thread_ids_for_room(target.room_id)
        assert target.resolved_thread_id not in restarted.active_working_thread_ids_for_room(target.room_id)


async def test_a_stopped_bot_holds_no_conversation_for_an_approval_that_pauses_later(tmp_path: Path) -> None:
    """Stopping a bot stops it following its principal's approvals, so only its replacement holds what pauses next."""
    store = EventJournalStore.open_sqlite(tmp_path / "shared.db")
    bot = _bot(tmp_path, journal_store=store)
    held, later = _target(thread_id="$held"), _target(thread_id="$later")

    async def pause(approval_id: str, target: MessageTarget) -> None:
        paused = PausedReply(bot._journal_principal_id, approval_id, target.room_id, target.resolved_thread_id)
        await store.backend.write(lambda transaction: approval_signals.paused(transaction, paused))

    try:
        await bot._take_over_replies()
        await pause("approval-1", held)
        assert bot._response_runner.lifecycle_coordinator.approval_holds(held.room_id, held.resolved_thread_id)
        await bot.stop()
        await pause("approval-2", later)
        assert not bot._response_runner.lifecycle_coordinator.approval_holds(later.room_id, later.resolved_thread_id)
    finally:
        await store.close()


async def test_deleting_the_message_of_a_paused_reply_cancels_its_approval_and_removes_the_reply(
    tmp_path: Path,
) -> None:
    """The deletion cancels the approval as a Stop would: its cards expire, the reply goes, and the conversation frees."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        paused = await _reply(bot)
        assert paused.event_id is not None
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
        with _journal_wakes(bot) as wakes:
            await bot._on_redaction(room, redaction)
        assert wakes == [("$event",)]
        await _run_approval_wakes(bot, wakes)

        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert await bot._journal_store.principal("router@shared").approvals.pending_approval_room_ids() == ()
        assert not bot._response_runner.lifecycle_coordinator.approval_holds(
            _target().room_id,
            _target().resolved_thread_id,
        )

        async def redacted() -> rl.Reply:
            while (reply := await _reply(bot)).redaction_pending:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            return reply

        gone = await asyncio.wait_for(redacted(), timeout=5)
        assert gone.state is rl.ReplyState.GONE
        assert paused.event_id in [call.args[1] for call in bot.client.room_redact.await_args_list]
        # No note is written over a reply that goes.
        assert "Response cancelled by user" not in _sent_bodies(bot)[-1]


async def _reply_in(bot: AgentBot, state: rl.ReplyState) -> rl.Reply:
    """Wait until the reply for ``$event`` exists and is in ``state``."""

    async def reached() -> rl.Reply:
        while (reply := await bot._reply_runtime.store.replies.for_sources(("$event",))) is None or (  # noqa: ASYNC110
            reply.state is not state
        ):
            await asyncio.sleep(0.01)
        return reply

    return await asyncio.wait_for(reached(), timeout=5)


@asynccontextmanager
async def _responding_in_place(bot: AgentBot) -> AsyncIterator[asyncio.Task[object]]:
    """Start a response whose run waits in place for its CLI call's approval; yield it once the cards are out."""
    runner = unwrap_extracted_collaborator(bot._response_runner)

    async def wait_in_place(*_args: object, **_kwargs: object) -> str:
        # An agent CLI call inside the run asks for approval and waits for it here.
        context = get_tool_runtime_context()
        assert context is not None
        assert context.cli_approval_handler is not None
        cli_call = {"kind": "agent_cli", "call_id": "inner", "parent_bash_call_id": "bash"}
        await context.cli_approval_handler(replace(_paused(), cli_call=cli_call))
        return "Never answered."

    published = asyncio.Event()
    publish_generation = runner.approvals._publish_generation

    async def publish_then_signal(*args: object, **kwargs: object) -> None:
        await publish_generation(*args, **kwargs)
        published.set()

    with (
        patch_response_runner_module(
            stream_agent_response=_model_stream(AsyncMock(side_effect=wait_in_place)),
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ),
        patch.object(runner.approvals, "_publish_generation", new=publish_then_signal),
    ):
        response = asyncio.create_task(runner.generate_response(_plain_request(_target())))
        # The cards are out and the run waits for the decision.
        await asyncio.wait_for(published.wait(), timeout=5)
        yield response


async def test_stop_on_a_reply_waiting_in_place_cancels_its_wait_through_its_approval(tmp_path: Path) -> None:
    """A Stop during a response-local approval wait cancels the waiting span; the approval's settlement ends the reply."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        runner = unwrap_extracted_collaborator(bot._response_runner)
        async with _responding_in_place(bot) as response:
            waiting = await _reply_in(bot, rl.ReplyState.PAUSED)
            # The wait keeps its span, and with it the Stop button.
            assert waiting.current_span_id is not None
            with _journal_wakes(bot) as wakes:
                stop = await _stop(bot, "$sent1", 5)
                assert await asyncio.wait_for(stop, timeout=5)
                await asyncio.wait_for(response, timeout=5)
        # The Stop fenced the approval and woke its source, but the cancelled
        # wait already ran its settlement, which expired the cards.
        assert wakes == [("$event",)]
        assert await runner.handoff_approval_source("$event") is None
        assert await bot._journal_store.principal("router@shared").approvals.pending_approval_room_ids() == ()

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.CANCELLED
        assert not reply.unapplied_stop
        assert reply.approval_id is None
        assert await _span_kinds(bot) == [(rl.SpanKind.TURN, rl.SpanOutcome.CANCELLED)]
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert not await bot._reply_runtime.store.is_pending("$event")
        assert _sent_bodies(bot)[-1] == "Reading document\n\n**[Response cancelled by user]**"


@pytest.mark.parametrize("answers", [True, False])
async def test_a_turn_approved_in_place_settles_through_its_approval(tmp_path: Path, answers: bool) -> None:
    """A run whose CLI call was approved while it waited ends its reply once, with the answer or the error note."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        runner = unwrap_extracted_collaborator(bot._response_runner)

        read = MemoryExposure("plugin:notes", "read")

        async def approved_in_place(*_args: object, **_kwargs: object) -> str:
            context = get_tool_runtime_context()
            assert context is not None
            assert context.cli_approval_handler is not None
            cli_call = {"kind": "agent_cli", "call_id": "inner", "parent_bash_call_id": "bash"}
            paused = _paused()
            requirement = RunRequirement(tool_execution=paused.tools[0])
            await context.cli_approval_handler(replace(paused, cli_call=cli_call, requirements=(requirement,)))
            if not answers:
                msg = "model down"
                raise RuntimeError(msg)
            assert context._memory_exposures is not None
            context._memory_exposures.append(read)
            return "Done reading."

        store = runner.deps.approval_store
        with (
            patch.object(type(store), "checkpoint_memory_exposures", wraps=store.checkpoint_memory_exposures) as save,
            patch_response_runner_module(
                stream_agent_response=_model_stream(AsyncMock(side_effect=approved_in_place)),
                should_use_streaming=AsyncMock(return_value=False),
                typing_indicator=_noop_typing,
            ),
        ):
            # A model error ends the reply rather than raising out of the turn.
            await runner.generate_response(_plain_request(_target()))
        if await bot.journal_principal().approvals.approval_continuation_for_source("$event") is not None:
            # A failure settles from the source worker the fence woke.
            await _run_approval_wakes(bot, [("$event",)])

        reply = await _reply(bot)
        assert reply.state is (rl.ReplyState.COMPLETED if answers else rl.ReplyState.FAILED)
        assert reply.approval_id is None
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert not await bot._reply_runtime.store.is_pending("$event")
        if answers:
            save.assert_awaited_once()
            assert save.await_args.args[1] == (("plugin:notes", "read"),)
            assert _sent_bodies(bot)[-1] == "Done reading."
        else:
            assert "model down" in _sent_bodies(bot)[-1]


async def test_stop_during_an_approval_resume_cancels_it_through_its_approval(tmp_path: Path) -> None:
    """A Stop on a resuming reply cancels the resume span; the approval's settlement shows the note."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        resuming = asyncio.Event()
        response = asyncio.create_task(_respond(bot, resume=_resume_until_cancelled(resuming)))
        await asyncio.wait_for(resuming.wait(), timeout=5)
        with _journal_wakes(bot) as wakes:
            stop = await _stop(bot, "$sent1", 5)
            assert await asyncio.wait_for(stop, timeout=5)
            await asyncio.wait_for(response, timeout=5)
        # The cancelled resume already ran the settlement its wake asked for.
        assert wakes == [("$event",)]
        runner = unwrap_extracted_collaborator(bot._response_runner)
        assert await runner.handoff_approval_source("$event") is None

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.CANCELLED
        assert not reply.unapplied_stop
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.CANCELLED),
        ]
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert not await bot._reply_runtime.store.is_pending("$event")
        # The Stop keeps what the reply showed and adds its note, as on any reply.
        assert _sent_bodies(bot)[-1] == "Reading document\n\n**[Response cancelled by user]**"


async def test_a_shutdown_during_an_approval_resume_leaves_it_for_replay(tmp_path: Path) -> None:
    """A process stop leaves the resume span as a crash would; recovery hands it back to replay, which may claim it."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        resuming = asyncio.Event()
        response = asyncio.create_task(_respond(bot, resume=_resume_until_cancelled(resuming)))
        await asyncio.wait_for(resuming.wait(), timeout=5)
        request_task_cancel(response, process_shutdown=True)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(response, timeout=5)

        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, None),
        ]
        failing = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert failing is not None
        assert failing.state == "failing"
        runner = unwrap_extracted_collaborator(bot._response_runner)
        await dispatch_approval(runner.approvals, failing, target=_target())

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.ACTIVE
        assert reply.current_span_id is None
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.RELEASED),
        ]
        assert await bot._reply_runtime.store.is_pending("$event")


async def test_shutdown_during_approval_final_upload_leaves_it_owed_without_retrying(tmp_path: Path) -> None:
    """A retiring resume must not restart the sidecar its cancellation just interrupted."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        principal = bot.journal_principal()
        uploading = asyncio.Event()

        async def upload(**_kwargs: object) -> None:
            if uploading.is_set():
                msg = "retiring runtime tried to upload twice"
                raise nio.LocalProtocolError(msg)
            uploading.set()
            await asyncio.Event().wait()

        bot.client.upload.side_effect = upload
        resume = AsyncMock(return_value=CompletedApprovalRun("x" * 70_000, {}))
        response = asyncio.create_task(_respond(bot, resume=resume))
        try:
            await asyncio.wait_for(uploading.wait(), timeout=5)
            claimed = await principal.approvals.approval_continuation_for_source("$event")
            assert claimed is not None
            pending, outcome = await read_final(principal, claimed)
            assert pending is not None
            assert pending.response_intent is not None
            assert pending.payload is None
            assert not pending.attempted
            assert outcome is rl.SpanOutcome.COMPLETED
        finally:
            request_task_cancel(response, process_shutdown=True)
        await asyncio.wait_for(response, timeout=2)
        bot.client.upload.assert_awaited_once()
        assert await read_final(principal, claimed) == (pending, rl.SpanOutcome.COMPLETED)
        assert await principal.approvals.approval_continuation_for_source("$event") is not None


async def test_a_failed_resume_shows_its_failure_and_ends_the_reply(tmp_path: Path) -> None:
    """The resume span ends first; the continuation's settlement writes the note and fails the reply."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        await _respond(bot, resume=AsyncMock(side_effect=RuntimeError("tool exploded")))

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.FAILED
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.FAILED),
        ]
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        assert "tool exploded" in _sent_bodies(bot)[-1]


@pytest.mark.parametrize("suffix", ["", '\n\n```interactive\n{"question": "unfinished'])
async def test_a_chained_pause_pauses_the_resume_span_and_the_next_resume_answers(tmp_path: Path, suffix: str) -> None:
    """Each generation is one resume span; the chained pause is written with the continuation's advance."""
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        resume = AsyncMock(
            side_effect=[
                _paused(run_id="run-2", text=f"Reading the second document{suffix}"),
                CompletedApprovalRun("Both read.", {}),
            ],
        )
        await _respond(bot, resume=resume)

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.COMPLETED
        assert await _span_kinds(bot) == [
            (rl.SpanKind.TURN, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.PAUSED),
            (rl.SpanKind.APPROVAL_RESUME, rl.SpanOutcome.COMPLETED),
        ]
        assert _sent_bodies(bot) == ["Thinking...", "Reading document", "Reading the second document", "Both read."]


async def test_a_relabelled_approval_segment_reconciles_only_within_its_continuation_group() -> None:
    """A later label finds earlier records, but a reused ID is ambiguous only inside the same segment."""
    turn = rl.Span(
        span_id="turn",
        reply_id="reply",
        kind=rl.SpanKind.TURN,
        delivery_id="$event",
        sources=ResponseSources(("$event",), ("$event",)),
        bot_generation="generation",
        claimed_at_ns=1,
        base_sequence=0,
    )
    first = replace(turn, span_id="first-resume", kind=rl.SpanKind.APPROVAL_RESUME, claimed_at_ns=2)
    second = replace(first, span_id="second-resume", claimed_at_ns=3)
    replay = replace(turn, span_id="replay", kind=rl.SpanKind.REPLAY, claimed_at_ns=4)
    earlier = ToolTraceEntry(type="tool_call_started", tool_name="echo", tool_call_id="earlier")
    reused = replace(earlier, tool_call_id="reused")
    initial = Segment(
        kind="answer",
        text="🔧 `echo` [1] ⏳\n\n🔧 `echo` [2] ⏳",
        span_id=turn.span_id,
        tool_trace=(earlier, reused),
    )
    continued = continued_by(continued_by(Presentation(segments=(initial,)), first.span_id), second.span_id)
    shown = with_answer(
        continued,
        Segment(kind="answer", text="🔧 `echo` [1] ⏳", span_id=replay.span_id, tool_trace=(reused,)),
    )

    def row(entry: ToolTraceEntry) -> tuple[str, ...]:
        return tuple(map(json.dumps, serialize_tool_trace((entry,), include_internal=True)))

    store = AsyncMock(spec=ReplyStore)
    store.tool_calls_by_span.return_value = {
        turn.span_id: row(replace(earlier, type="tool_call_completed", result_preview="from the turn")),
        first.span_id: row(replace(reused, type="tool_call_completed", result_preview="from the first resume")),
        second.span_id: row(reused),
        replay.span_id: row(replace(reused, type="tool_call_completed", result_preview="from the replay")),
    }

    assert await recorded_pending_tool_calls(store, turn.reply_id, Presentation()) == {}
    recorded = await recorded_pending_tool_calls(store, turn.reply_id, shown, spans=(turn, first, second, replay))
    _, trace = render_body(after_restart(shown, recorded_by_span=recorded))

    store.spans.assert_not_awaited()
    store.tool_calls_by_span.assert_awaited_once_with((turn.span_id, first.span_id, second.span_id, replay.span_id))
    assert [(entry.tool_call_id, entry.is_error, entry.result_preview) for entry in trace] == [
        ("earlier", False, "from the turn"),
        ("reused", True, "Interrupted before returning a result; outcome unknown."),
        ("reused", False, "from the replay"),
    ]


async def test_a_call_nobody_approved_says_why_also_for_a_tool_with_private_results() -> None:
    """The reason is no result of the tool, so the rules that hide such a tool's results do not reach it."""
    pending = ToolTraceEntry(type="tool_call_started", tool_name="workflow_write", tool_call_id="start")
    waiting = Segment(kind="answer", text="🔧 `workflow_write` [1] ⏳", span_id="turn", tool_trace=(pending,))
    shown = Presentation(segments=(waiting,))
    store = AsyncMock(spec=ReplyStore)
    store.spans.return_value = ()
    store.tool_calls_by_span.return_value = {}

    recorded = await recorded_pending_tool_calls(
        store,
        "reply",
        shown,
        unapproved={("start", "workflow_write"): "Too early."},
    )
    _, (entry,) = render_body(with_trailing_note(shown, note_segment(NoteKind.CANCELLED), recorded_by_span=recorded))

    assert (entry.type, entry.is_error, entry.result_preview) == ("tool_call_completed", True, "Too early.")


async def test_a_resume_records_each_edit_below_earlier_work(tmp_path: Path) -> None:  # noqa: PLR0915
    """Two edits with the same body keep their own trace and team state, and the earlier span appears once."""
    earlier = Segment(kind="answer", text="Earlier partial", span_id="earlier-span")
    resuming = False
    first_captured = asyncio.Event()
    release_first = asyncio.Event()

    async def streaming(*_args: object, **_kwargs: object) -> bool:
        # The paused answer was blocking; the resume streams its progress.
        return resuming

    async def pausing_on_its_call(*_args: object, **_kwargs: object) -> AsyncIterator[object]:
        yield "Reading document"
        yield ToolStarted(ReportedCall("call-run-1", "read_document", {}))
        raise ResponsePausedForApproval(_paused())

    async def resume_with_progress(
        *_args: object,
        progress: ProgressPublisher | None = None,
        **_kwargs: object,
    ) -> CompletedApprovalRun:
        assert progress is not None
        handle = current_span()
        assert handle is not None
        collected = CollectedStreamPresentation(show_tool_calls=True, replaces_text=True)
        call = ReportedCall("resumed-call", "read_document", {})
        collected.start_tool(call)
        # A structured document can change the trace without changing the body.
        collected.show_text("Reading document, then more")
        steps = ["running"]
        chunk = StructuredStreamChunk(collected.response_text, collected.tool_trace, {"steps": steps})
        await progress(chunk)
        try:
            await asyncio.wait_for(first_captured.wait(), timeout=5)
            running = collected.tool_trace[0]
            collected.complete_tool(replace(call, result="read"))
            assert running is collected.tool_trace[0]
            steps.append("completed")
            await progress(chunk)
            handle.ai_run_progress.set_workflow_progress({"version": 1, "tools": {"count": 1}})
        finally:
            release_first.set()
        return CompletedApprovalRun("Approved answer.", {})

    direct_transport_allowed = _StreamingResponse._direct_transport_allowed

    async def hold_first_captured_edit(streaming: _StreamingResponse) -> bool:
        if resuming and not first_captured.is_set():
            first_captured.set()
            await asyncio.wait_for(release_first.wait(), timeout=5)
        return await direct_transport_allowed(streaming)

    async with _approval_bot(tmp_path, requires_human=False) as bot:
        bot.config.defaults.show_tool_calls = True
        runtime_type = type(bot._reply_runtime)
        claim = runtime_type.claim_approval_resume
        runner = unwrap_extracted_collaborator(bot._response_runner)

        async def claim_below_an_earlier_attempt(runtime: object, *args: object, **kwargs: object) -> object:
            nonlocal resuming
            resuming = True

            def below_earlier(current: rl.Reply) -> rl.Transition:
                shown = decode_presentation(current.presentation)
                prefixed = encode_presentation(
                    replace(shown, segments=(earlier, note_segment(NoteKind.RESTART), *shown.segments)),
                )
                return rl.Transition(
                    outcome=rl.Outcome.APPLIED,
                    reply=replace(current, presentation=prefixed, possibly_shown=prefixed),
                )

            await bot._reply_runtime.store.replies.update((await _reply(bot)).reply_id, below_earlier)
            return await claim(runtime, *args, **kwargs)  # type: ignore[arg-type]

        recorded: list[Presentation] = []
        write_ahead = ReplyStore.write_ahead

        async def record_write_ahead(store: ReplyStore, **kwargs: object) -> object:
            recorded.append(decode_presentation(str(kwargs["shown"])))
            return await write_ahead(store, **kwargs)  # type: ignore[arg-type]

        with (
            patch.object(runtime_type, "claim_approval_resume", claim_below_an_earlier_attempt),
            patch_response_runner_module(
                stream_agent_response=pausing_on_its_call,
                should_use_streaming=AsyncMock(side_effect=streaming),
                typing_indicator=_noop_typing,
            ),
            patch.object(type(runner.approvals), "_continue_entity_call", AsyncMock(side_effect=resume_with_progress)),
            patch.object(ReplyStore, "write_ahead", record_write_ahead),
            patch.object(_StreamingResponse, "_direct_transport_allowed", hold_first_captured_edit),
        ):
            await runner.generate_response(_plain_request(_target()))

        first, second, final = _sent_bodies(bot)[-3:]
        assert first == second
        assert first.startswith("Earlier partial")
        assert first.endswith("Reading document, then more")
        edits = [
            visible_content(call.kwargs["content"])
            for call in bot.client.room_send.await_args_list
            if stream_status(call.kwargs["content"]) == STREAM_STATUS_STREAMING
        ]
        for shown, content, trace_type, state in zip(
            recorded,
            edits,
            ("tool_call_started", "tool_call_completed"),
            (["running"], ["running", "completed"]),
            strict=True,
        ):
            body, trace = render_body(shown)
            assert body == content["body"] == first
            assert body.count("Earlier partial") == 1
            assert list(trace) == message_tool_trace(content)
            assert [entry.type for entry in trace] == [trace_type]
            assert shown.segments[-1].team_state == {"steps": state}
            assert shown.ai_run is not None
            assert shown.ai_run["tools"] == {"count": 1}
        assert final.startswith("Earlier partial")
        assert final.endswith("Approved answer.")
        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.COMPLETED
        # What recovery restores for after-response hooks is what the room shows.
        frozen = await bot.journal_principal().load_matrix_delivery(delivery_id="$event", stage=DeliveryStage.FINAL)
        assert frozen is not None
        assert (await runner.approvals._approval_outcome_from_delivery(frozen)).final_visible_body == final


@pytest.mark.parametrize(
    ("show_tool_calls", "source_kind", "shown"),
    [
        (True, "message", True),
        (False, "message", False),
        (True, SILENT_SCHEDULE_SOURCE_KIND, True),
        (False, SILENT_SCHEDULE_SOURCE_KIND, False),
    ],
)
async def test_a_resumed_run_s_calls_tell_their_hooks_whether_the_reply_it_continues_shows_them(
    tmp_path: Path,
    show_tool_calls: bool,
    source_kind: str,
    shown: bool,
) -> None:
    """The calls an approved run makes once it resumes read as its turn's did: shown only in a visible reply showing them."""
    seen: list[tuple[bool, str | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.shown, ctx.chat_preview()))

    policy = tool_policy(HookRegistry.empty())

    async def read_document(**kwargs: object) -> str:
        return f"read {kwargs['name']}"

    async def resume(*_args: object, tool_context: ToolRuntimeContext, **_kwargs: object) -> CompletedApprovalRun:
        with tool_runtime_context(tool_context):
            await policy("read_document", read_document, {"name": "notes"})
        return CompletedApprovalRun("Read.", {})

    async def pausing_on_its_call(*_args: object, **_kwargs: object) -> AsyncIterator[object]:
        yield "Reading document"
        # The reply shows the call it asks approval for, where it shows tool calls.
        yield ToolStarted(ReportedCall(tool_call_id="call-run-1", tool_name="read_document", tool_args={}))
        raise ResponsePausedForApproval(_paused())

    async with _approval_bot(tmp_path, requires_human=False) as bot:
        bot.config.defaults.show_tool_calls = show_tool_calls
        publish_hook_plugin(bot.config, bot.runtime_paths, "call-mirror", [before])
        runner = unwrap_extracted_collaborator(bot._response_runner)
        with (
            patch_response_runner_module(
                stream_agent_response=pausing_on_its_call,
                should_use_streaming=AsyncMock(return_value=False),
                typing_indicator=_noop_typing,
            ),
            patch.object(type(runner.approvals._approval_execution), "continue_run", AsyncMock(side_effect=resume)),
        ):
            request = _plain_request(_target())
            origin = message_origin(source_kind=source_kind)
            await runner.generate_response(
                replace(request, response_envelope=replace(request.response_envelope, origin=origin)),
            )

        assert (await _reply(bot)).state is rl.ReplyState.COMPLETED
    assert seen == [(shown, "name=notes" if shown else None)]


async def test_each_resume_continues_the_answer_its_reply_paused_with(tmp_path: Path) -> None:
    """A resume continues the source answer and trace its reply's records keep, not what Matrix showed."""
    trace = ToolTraceEntry(type="tool_call_started", tool_name="read_document", tool_call_id="call-run-1")
    # A streamed pause shows its interactive question rendered, while its records keep the source answer.
    source = f'Reading document\n\n```interactive\n{{"question":"Choose","options":[{_YES_OPTION}]}}\n```'
    rendered = interactive.parse_and_format_interactive(source, extract_mapping=True).formatted_text
    assert rendered != source
    first = replace(_paused(text=source), tool_trace=(trace,))
    continue_run = AsyncMock(
        side_effect=[
            _paused(run_id="run-2", text="Reading the second document"),
            CompletedApprovalRun("Both read.", {}),
        ],
    )
    async with _approval_bot(tmp_path, requires_human=False) as bot:
        runner = unwrap_extracted_collaborator(bot._response_runner)
        with (
            patch_response_runner_module(
                stream_agent_response=_pausing_stream(first),
                should_use_streaming=AsyncMock(return_value=True),
                typing_indicator=_noop_typing,
            ),
            patch.object(type(runner.approvals._approval_execution), "continue_run", continue_run),
        ):
            await runner.generate_response(_plain_request(_target()))

        assert (await _reply(bot)).state is rl.ReplyState.COMPLETED
        assert [call.kwargs["paused_answer"] for call in continue_run.await_args_list] == [
            PausedAnswer(text=source, tool_trace=(trace,)),
            PausedAnswer(text="Reading the second document"),
        ]
        bodies = _sent_bodies(bot)
        assert bodies[0] == "Thinking..."
        assert rendered in bodies
        assert source not in bodies
        assert bodies[-2:] == ["Reading the second document", "Both read."]


async def test_an_edit_of_a_paused_reply_runs_nothing(tmp_path: Path) -> None:
    """Without the edit regenerator's Stop, the approval holds its reply, so a regeneration claims nothing."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        paused = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert paused is not None
        await _admit_edit(bot)
        runner = unwrap_extracted_collaborator(bot._response_runner)
        model = AsyncMock(return_value="Unreachable.")
        claimed = AsyncMock()
        sends = len(_sent_bodies(bot))
        with patch_response_runner_module(
            stream_agent_response=_model_stream(model),
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing,
        ):
            regeneration = replace(_regeneration(answer_event_id="$sent1"), on_reply_claimed=claimed)
            assert await runner.generate_response(regeneration) == Unclaimed(UnclaimedReason.NOTHING_TO_RUN)

        model.assert_not_awaited()
        claimed.assert_not_awaited()
        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.PAUSED
        assert reply.approval_id == paused.approval_id
        assert await bot.journal_principal().approvals.approval_continuation_for_source("$event") == paused
        assert await _span_kinds(bot) == [(rl.SpanKind.TURN, rl.SpanOutcome.PAUSED)]
        assert len(_sent_bodies(bot)) == sends


async def test_a_failure_note_that_could_not_be_sent_is_resent_not_written_again(tmp_path: Path) -> None:
    """Settlement retries resend the one note row it recorded, then finish the reply."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        runner = unwrap_extracted_collaborator(bot._response_runner)
        continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert continuation is not None
        failing = await runner.approvals._request_failure(continuation, _CARD_PUBLICATION_FAILED)
        assert failing is not None
        before = (await _reply(bot)).reply_sequence

        flaky = _FlakyHomeserver(failures=2)
        with patch("mindroom.delivery_gateway.send_frozen_outcome", new=flaky.send):
            assert not await runner.approvals._settle(failing, _CARD_PUBLICATION_FAILED)
            assert not await runner.approvals._settle(failing, _CARD_PUBLICATION_FAILED)
            assert await runner.approvals._settle(failing, _CARD_PUBLICATION_FAILED)

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.FAILED
        assert reply.reply_sequence == before + 1
        assert reply.confirmed_seq == reply.reply_sequence
        # The failure note goes below what the reply showed.
        assert _sent_bodies(bot)[-1] == "Reading document\n\nCard publication failed"


async def test_a_stop_recorded_before_the_failure_note_decides_it(tmp_path: Path) -> None:
    """A Stop that lands while a failed approval settles makes its note the cancellation, as its state is."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        await _respond(bot)
        runner = unwrap_extracted_collaborator(bot._response_runner)
        gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
        continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert continuation is not None
        failing = await runner.approvals._request_failure(continuation, _CARD_PUBLICATION_FAILED)
        assert failing is not None
        # The Stop commits on the reply before this settlement writes its note.
        assert await gateway.stop_reply("$sent1", 5, room_id=_target().room_id, may_wait=False)

        assert await runner.approvals._settle(failing, _CARD_PUBLICATION_FAILED)

        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.CANCELLED
        # The Stop keeps what the reply showed and adds its note, as on any reply.
        assert _sent_bodies(bot)[-1] == "Reading document\n\n**[Response cancelled by user]**"


async def test_a_pause_whose_send_failed_once_still_waits_for_its_approval(tmp_path: Path) -> None:
    """The pause row commits with the continuation, so a refused send leaves it owed, not the approval failed."""
    async with _approval_bot(tmp_path, requires_human=True) as bot:
        real_send = _FlakyHomeserver(failures=0).real
        failed: list[str] = []

        async def refuse_the_pause_once(*args: object, **kwargs: object) -> object:
            content = args[2] if len(args) > 2 else kwargs.get("content")
            new_content = content.get("m.new_content", {}) if isinstance(content, dict) else {}
            if not failed and new_content.get("body") == "Reading document":
                failed.append("pause")
                return MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "homeserver hiccup")
            return await real_send(*args, **kwargs)

        with patch("mindroom.delivery_gateway.send_frozen_outcome", new=refuse_the_pause_once):
            await _respond(bot)

        assert failed == ["pause"]
        continuation = await bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert continuation is not None
        assert continuation.state == "waiting"
        reply = await _reply(bot)
        assert reply.state is rl.ReplyState.PAUSED
        assert reply.confirmed_seq != reply.reply_sequence
        assert (await bot._delivery_gateway.recover_deliveries()).complete
        reply = await _reply(bot)
        assert reply.confirmed_seq == reply.reply_sequence
        assert _sent_bodies(bot)[-1] == "Reading document"
