"""Restart replay through the journal worker, gate and real reply lifecycle."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.config.agent import RoomConfig
from mindroom.constants import MID_TURN_MODE_KEY, SUBMISSION_CONTENT_KEY, VOICE_PREFIX
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.hooks.context import ResponseDraft
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.media import MATRIX_MEDIA_EVENT_TYPES
from mindroom.matrix.projected_events import projected_event
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import COMPACTIONS_CONTENT_KEY, STREAM_STATUS_COMPLETED, STREAM_STATUS_KEY
from mindroom.response_lifecycle import ResponseHookService
from mindroom.response_payload_preparation import _STEER_CONTINUATION_LINE
from mindroom.response_runner import ResponseRunner
from mindroom.runtime_shutdown import CONFIG_RELOAD_SHUTDOWN, ORDERLY_SHUTDOWN, SYNC_RESTART_SHUTDOWN
from mindroom.session_ids import create_session_id
from mindroom.tool_jobs.control import current_pending_human_messages
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.voice import handler as voice_handler
from tests.access_schema_support import with_responder_access
from tests.bot_helpers import _matrix_room, _room_audio_event, make_test_agent_bot, unique_room_send_responses
from tests.response_runner_helpers import _noop_typing
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import patch_response_runner_module
from tests.test_live_message_coalescing import _image_event, _make_bot, _make_config, _text_event, _wait_for
from tests.test_reply_compactions import _start as _compaction_started
from tests.test_reply_records_approvals import (
    _configure_approval_test_transport,
    _paused,
    _pausing_stream,
    _resume_until_cancelled,
)
from tests.test_reply_records_turns import _model_stream, _sent_bodies
from tests.test_tool_job_follow_ups import _ended, _runner_owner, _runner_runtime
from tests.threading_helpers import seed_hydrated_conversation

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable
    from pathlib import Path
    from typing import Literal

    from mindroom.bot import AgentBot
    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.config.main import Config
    from mindroom.conversation_resolver import MessageContext
    from mindroom.delivery_gateway import ResponseIdentity
    from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
    from mindroom.dispatch_handoff import DispatchEvent, DispatchPayloadMetadata
    from mindroom.matrix.media import MatrixMediaEvent
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.runtime_shutdown import RuntimeShutdownIntent
    from mindroom.turn_policy import DispatchPlan, PreparedDispatch, TurnPolicy

_ROOM = "!room:localhost"
_USER = "@user:localhost"
_SECOND_USER = "@second:localhost"
_BOT = "@mindroom_test_agent:localhost"
_ROOT = "$root"
_NEXT = "$next"
_OTHER = "$other"
_AT = 1_700_000_000_000
_PARTIAL = "Here is the first finding."


@asynccontextmanager
async def _bot(
    path: Path,
    prefix: str,
    *,
    mode: Literal["thread", "room"] = "thread",
    debounce_ms: int = 0,
    shutdown_intent: RuntimeShutdownIntent = SYNC_RESTART_SHUTDOWN,
) -> AsyncIterator[AgentBot]:
    bot = _make_bot(path, debounce_ms=debounce_ms)
    with_responder_access(bot.config, bot.agent_name, users=(_USER, _SECOND_USER))
    bot.config.agents[bot.agent_name].thread_mode = mode
    bot.client.rooms = {_ROOM: _matrix_room(_ROOM, _BOT, user_ids=(_USER, _SECOND_USER, _BOT))}
    unique_room_send_responses(bot.client, prefix=prefix)

    async def download(*, mxc: str) -> nio.DownloadResponse:
        if mxc == "mxc://localhost/test-audio":
            return nio.DownloadResponse(b"OggS" + b"\0" * 32, "audio/ogg", "voice.ogg")
        return nio.DownloadResponse(b"\xff\xd8\xff" + b"\0" * 32, "image/jpeg", "photo.jpg")

    bot.client.download = AsyncMock(side_effect=download)
    if shutdown_intent is ORDERLY_SHUTDOWN:
        cast("AsyncMock", bot.client).begin_process_shutdown_transport_fence = Mock()
    streaming = bot.config.defaults.streaming
    streaming.update_interval = streaming.min_update_interval = streaming.max_idle = 0.0
    journal = bot.orchestrator._open_journal
    assert journal is not None
    try:
        await bot._journal_store.load_approval_signals()
        await bot._take_over_replies()
        yield bot
    finally:
        try:
            await bot.stop(shutdown_intent=shutdown_intent)
        finally:
            await journal.close()


async def _admit(bot: AgentBot, *events: nio.Event, actionable: bool = True) -> None:
    event_class = EventClass.ACTIONABLE if actionable else EventClass.CONTEXT_ONLY
    for event in events:
        kind = EventKind.MEDIA if isinstance(event, MATRIX_MEDIA_EVENT_TYPES) else EventKind.MESSAGE
        await bot.journal_principal().admit(
            _inbound_event(_ROOM, event, kind, event_class),
            projected_event(_ROOM, event),
        )
    bot._journal_dispatcher.wake()


async def _settled(bot: AgentBot, *source_ids: str) -> None:
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        for source_id in source_ids:
            while await bot.journal_principal().is_pending(source_id):  # noqa: ASYNC110 - Poll durable settlement.
                await asyncio.sleep(0.01)


async def _interrupt(
    path: Path,
    event: nio.Event,
    *companions: nio.Event,
    visible: bool = True,
    quoted_parent: str | None = None,
    compacting: bool = False,
) -> rl.Reply:
    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        assert ctx.reply_to_event_id == event.event_id
        if compacting:
            assert ctx.compaction_lifecycle is not None
            await ctx.compaction_lifecycle.start(_compaction_started())
        yield _PARTIAL
        await asyncio.Event().wait()

    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=visible),
        typing_indicator=_noop_typing,
    ):
        async with _bot(path, "$before-", debounce_ms=500 if companions else 0) as bot:
            if isinstance(event, nio.RoomMessageAudio):
                bot.config.voice.enabled = True
            context_id = quoted_parent or (_ROOT if event.event_id != _ROOT else None)
            if context_id is not None:
                await _admit(
                    bot,
                    _text_event(event_id=context_id, body="Inventory", server_timestamp=_AT),
                    actionable=False,
                )
            await seed_hydrated_conversation(bot, room_id=_ROOM, thread_id=_ROOT)
            bot.release_pending_turn_journal_replay()
            await _admit(bot, *companions, event)
            store = bot.journal_principal()
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                while True:
                    reply = await store.replies.for_sources((*[item.event_id for item in companions], event.event_id))
                    if (
                        reply is not None
                        and reply.current_span_id is not None
                        and (not visible or (reply.event_id is not None and _PARTIAL in _sent_bodies(bot)))
                    ):
                        break
                    await asyncio.sleep(0.01)
            assert await store.is_pending(event.event_id)
            if compacting:
                assert any(
                    entry["status"] == "running"
                    for call in bot.client.room_send.await_args_list
                    for entry in call.kwargs["content"].get(COMPACTIONS_CONTENT_KEY, [])
                )
    return reply


@asynccontextmanager
async def _pause_preparation(
    bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    source_id: str,
    *,
    after_target: bool = False,
) -> AsyncIterator[tuple[PreparedTurn, PreparedDispatch | None]]:
    preparing: asyncio.Future[tuple[PreparedTurn, PreparedDispatch | None]] = asyncio.get_running_loop().create_future()
    resume = asyncio.Event()
    prepare = bot._turn_dispatcher._prepare_dispatch

    async def delay(turn: PreparedTurn) -> PreparedDispatch | None:
        if turn.event.event_id == source_id:
            prepared = await prepare(turn) if after_target else None
            if not preparing.done():
                preparing.set_result((turn, prepared))
            await resume.wait()
            return prepared if after_target else await prepare(turn)
        return await prepare(turn)

    monkeypatch.setattr(bot._turn_dispatcher, "_prepare_dispatch", delay)
    bot.release_pending_turn_journal_replay()
    try:
        yield await asyncio.wait_for(preparing, timeout=SETTLE_TIMEOUT_SECONDS)
    finally:
        resume.set()


def _follow_up(mode: str, *, sender: str = _USER) -> nio.RoomMessageText:
    event = _text_event(
        event_id=_NEXT,
        body="Where is the loading dock?",
        sender=sender,
        server_timestamp=_AT + 60_000,
        thread_id=_ROOT,
    )
    event.source["content"][MID_TURN_MODE_KEY] = mode
    return event


def _voice_event(event_id: str, *, thread_id: str | None) -> nio.RoomMessageAudio:
    event = _room_audio_event(sender=_USER, event_id=event_id, room_id=_ROOM, server_timestamp=_AT + 2)
    if thread_id is not None:
        event.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return event


def _observe_thread_wait(bot: AgentBot, monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    waiting = asyncio.Event()
    lifecycle = bot._response_runner.lifecycle_coordinator

    async def wait_for_idle(room_id: str, thread_id: str | None) -> None:
        if thread_id == _ROOT:
            waiting.set()
        await lifecycle.wait_for_thread_idle(room_id, thread_id)

    monkeypatch.setattr(bot._coalescing_gate, "_wait_for_thread_response_idle", wait_for_idle)
    return waiting


def _observe_admission_prerequisite(bot: AgentBot, monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    waiting = asyncio.Event()
    wait = bot._runtime_view.wait_for_admission_or_shutdown

    async def observe_wait(ready: Awaitable[object] | None = None) -> bool:
        if ready is not None:
            waiting.set()
        return await wait(ready)

    monkeypatch.setattr(bot._runtime_view, "wait_for_admission_or_shutdown", observe_wait)
    return waiting


async def _assert_idle(bot: AgentBot, thread_id: str | None, *source_ids: str) -> None:
    assert (await bot._coalescing_gate.drain_all()).completed
    assert await bot._response_runner.inbox.drain_inbox_responses()
    assert not bot.is_conversation_busy(_ROOM, thread_id)
    assert not any(bot._turn_store.has_live_turn_claim(source_id) for source_id in source_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("older", "quoted", "voice"),
    [(_ROOT, False, False), ("$interrupted", False, False), (_ROOT, True, False), (_ROOT, False, True)],
    ids=["root-overtake", "pending-thread-prompt", "quoted-room-reply", "voice-follow-up"],
)
async def test_interrupted_reply_completes_in_place_before_queued_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    older: str,
    *,
    quoted: bool,
    voice: bool,
) -> None:
    """An unrelated root can answer while interrupted work prepares in the same room."""
    source = _text_event(
        event_id=older,
        body="Count the crates",
        server_timestamp=_AT + 1,
        thread_id=None if older == _ROOT else _ROOT,
    )
    parent = "$quoted-parent" if quoted else None
    if parent is not None:
        source.source["content"]["m.relates_to"] = {"m.in_reply_to": {"event_id": parent}}
    shown = await _interrupt(tmp_path, source, quoted_parent=parent)
    assert shown.thread_id == _ROOT
    order: list[str | None] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        if voice and ctx.reply_to_event_id == _NEXT:
            assert f"{VOICE_PREFIX}Loading dock?" in str(ctx.model_prompt)
        if ctx.thread_id == _ROOT:
            order.append(ctx.reply_to_event_id)
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-") as bot:
            store = bot.journal_principal()
            follow_up: nio.Event = _follow_up("queue")
            if voice:
                bot.config.voice.enabled = True
                monkeypatch.setattr(
                    voice_handler,
                    "_handle_voice_message",
                    AsyncMock(return_value=f"{VOICE_PREFIX}Loading dock?"),
                )
                follow_up = _voice_event(_NEXT, thread_id=_ROOT)
                follow_up.source["content"][MID_TURN_MODE_KEY] = "queue"
            waiting = _observe_thread_wait(bot, monkeypatch)
            async with _pause_preparation(bot, monkeypatch, older):
                await _admit(
                    bot,
                    follow_up,
                    _text_event(event_id=_OTHER, body="When is lunch?", server_timestamp=_AT + 120_000),
                )
                await _settled(bot, _OTHER)
                other = await store.replies.for_sources((_OTHER,))
                assert other is not None
                assert other.state is rl.ReplyState.COMPLETED
                await _wait_for(lambda: waiting.is_set() or _NEXT in order)
                assert not order
            await _settled(bot, older, _NEXT)
            recovered = await store.replies.load(shown.reply_id)
            assert recovered is not None
            assert recovered.state is rl.ReplyState.COMPLETED
            assert recovered.event_id == shown.event_id
            assert order == [older, _NEXT]
            assert await bot._turn_store.is_handled(_ROOM, _NEXT)
            await _assert_idle(bot, _ROOT, older, _NEXT, _OTHER)


async def _assert_reclaimed_compacting_reply(bot: AgentBot, shown: rl.Reply) -> None:
    recovered = await bot.journal_principal().replies.load(shown.reply_id)
    assert recovered is not None
    assert recovered.state is rl.ReplyState.COMPLETED
    assert recovered.event_id == shown.event_id
    edits = [
        call.kwargs["content"]["m.new_content"]
        for call in bot.client.room_send.await_args_list
        if call.kwargs["content"].get("m.relates_to") == {"rel_type": "m.replace", "event_id": shown.event_id}
    ]
    assert edits[-1][STREAM_STATUS_KEY] == STREAM_STATUS_COMPLETED
    assert all(COMPACTIONS_CONTENT_KEY not in edit for edit in edits)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["still-due", "already-reported", "replacement"])
async def test_later_job_follow_up_waits_for_preparing_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Ordered journal dispatch leaves a later job source pending until the earlier reply can resume in place."""
    older, follow_up_id = "$interrupted", "job-follow-up:example:1"
    source = _text_event(event_id=older, body="Count the crates", server_timestamp=_AT + 1, thread_id=_ROOT)
    shown = await _interrupt(tmp_path, source, compacting=True)
    order: list[str | None] = []
    collect_on_replay = outcome == "already-reported"

    async with _bot(
        tmp_path,
        "$after-",
        shutdown_intent=CONFIG_RELOAD_SHUTDOWN if outcome == "replacement" else SYNC_RESTART_SHUTDOWN,
    ) as bot:
        key = ConversationKey(bot.agent_name, _ROOM, _ROOT, _USER, silent=False)
        owner = _runner_owner(key)
        runtime = await _runner_runtime(bot, tmp_path)
        store = bot.journal_principal()
        waiting = _observe_admission_prerequisite(bot, monkeypatch)

        async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
            order.append(ctx.reply_to_event_id)
            if ctx.reply_to_event_id is None or collect_on_replay:
                collected = await runtime.wait("work", owner=owner, depth=0, timeout=0)
                assert collected.job.result == "All crates counted."
                await runtime.acknowledge_wait("work", collected.claim)
            yield "An answer."

        try:
            # This unheld job can wake a new reply even though the interrupted reply is still open.
            await _ended(runtime, "work", BackgroundOutcome("completed", "All crates counted."), owner=owner)
            await bot.admit_job_follow_up(key, follow_up_id)
            with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
                async with _pause_preparation(bot, monkeypatch, older):
                    await _wait_for(lambda: waiting.is_set() or bool(order))
                    assert not order
                    gate = bot._runtime_view.response_admission_gate
                    assert gate.in_flight_response_count == 0
                    if outcome == "replacement":
                        # A reload can start while preparation is held, and draining wakes its deferred follow-up.
                        assert gate.close_if_idle()
                        bot._runtime_view.begin_draining()
                        inbox = bot._response_runner.inbox
                        await _wait_for(lambda: not inbox.has_live_inbox_response(follow_up_id))
                        assert await store.is_pending(follow_up_id)
                        assert not order
                        return
                    assert await store.is_pending(follow_up_id)
                await _settled(bot, older, follow_up_id)
                await _assert_idle(bot, _ROOT, older, follow_up_id)

            await _assert_reclaimed_compacting_reply(bot, shown)
            assert order == ([older] if collect_on_replay else [older, None])
            follow_up = await store.replies.for_sources((follow_up_id,))
            if collect_on_replay:
                assert follow_up is None
            else:
                assert follow_up is not None
                assert follow_up.state is rl.ReplyState.COMPLETED
            assert not await runtime.ended_jobs(key)
        finally:
            await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("addressed", "mode"),
    [(False, "queue"), (True, "queue"), (True, "steer")],
    ids=["refused-queue", "accepted-queue", "accepted-steer"],
)
async def test_only_a_real_replay_grants_mentions_follow_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    *,
    addressed: bool,
) -> None:
    """A preparation hold is not a mention; a started reply counts even without visible output."""
    monkeypatch.setattr(ResponseRunner, "_send_placeholder", AsyncMock(return_value=None))
    source = _text_event(event_id=_ROOT, body="Count the crates", server_timestamp=_AT)
    if addressed:
        source.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
    shown = await _interrupt(tmp_path, source, visible=False)
    order: list[str | None] = []

    async def before_response(
        _hooks: ResponseHookService,
        *,
        identity: ResponseIdentity,
        response_text: str,
        **_kwargs: object,
    ) -> ResponseDraft:
        return ResponseDraft(
            response_text,
            identity.response_kind,
            None,
            None,
            identity.response_envelope,
            suppress=identity.response_envelope.source_event_id == _ROOT,
        )

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        order.append(ctx.reply_to_event_id)
        if mode == "steer":
            if ctx.reply_to_event_id == _ROOT:
                waiting = current_pending_human_messages()
                assert waiting is not None
                await asyncio.wait_for(waiting.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
                return
            assert _STEER_CONTINUATION_LINE in str(ctx.model_prompt)
        yield "An answer."

    monkeypatch.setattr(ResponseHookService, "apply_before_response", before_response)
    with patch_response_runner_module(
        stream_agent_response=stream,
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing,
    ):
        async with _bot(tmp_path, "$after-") as bot:
            bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
            async with _pause_preparation(bot, monkeypatch, _ROOT):
                await _admit(bot, _follow_up(mode))
                await _wait_for(lambda: _NEXT in order or bot._coalescing_gate.has_pending_source_event(_NEXT))
            await _settled(bot, _ROOT, _NEXT)
            recovered = await bot.journal_principal().replies.load(shown.reply_id)
            assert recovered is not None
            assert recovered.event_id is None
            if not addressed:
                assert recovered.state is rl.ReplyState.GONE
            assert order == ([_ROOT, _NEXT] if addressed else [])
            assert await bot._turn_store.is_handled(_ROOM, _NEXT) is addressed
            await _assert_idle(bot, _ROOT, _ROOT, _NEXT)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["thread", "room"], ids=["same-thread-separates", "changed-room-route-batches"])
async def test_only_same_conversation_queue_waits_for_collecting_replayed_media(
    tmp_path: Path,
    mode: Literal["room", "thread"],
) -> None:
    """A native-thread replay owns its old reply; after a mode switch, ordinary room batching owns the target."""
    upload = _image_event(event_id="$photo", thread_id=_ROOT, server_timestamp=_AT + 1)
    shown = await _interrupt(tmp_path, upload)
    assert shown.thread_id == _ROOT
    targets: list[tuple[str | None, str | None]] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        targets.append((ctx.thread_id, ctx.session_id))
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-", mode=mode, debounce_ms=500) as bot:
            follow_up = (
                _follow_up("queue")
                if mode == "thread"
                else _text_event(event_id=_NEXT, body="Count the boxes in the photo", server_timestamp=_AT + 2)
            )
            await _admit(bot, follow_up)
            bot.release_pending_turn_journal_replay()
            await _settled(bot, upload.event_id, _NEXT)
            record = await bot._turn_store.get_turn_record(_NEXT)
            assert record is not None
            if mode == "thread":
                assert record.source_event_ids == (_NEXT,)
                assert targets == [(_ROOT, create_session_id(_ROOM, _ROOT))] * 2
                store = bot.journal_principal()
                recovered = await store.replies.load(shown.reply_id)
                assert recovered is not None
                assert recovered.state is rl.ReplyState.COMPLETED
                assert recovered.event_id == shown.event_id
                follow_up_reply = await store.replies.for_sources((_NEXT,))
                assert follow_up_reply is not None
                assert follow_up_reply.reply_id != shown.reply_id
            else:
                assert record.source_event_ids == (upload.event_id, _NEXT)
                assert targets == [(None, create_session_id(_ROOM, None))]
            await _assert_idle(bot, _ROOT if mode == "thread" else None, upload.event_id, _NEXT)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["native", "root", "native-mixed"])
async def test_interrupted_voice_replays_its_prepared_turn_before_another_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
) -> None:
    """The checkpoint and its original physical sources run before fresh Queue text."""
    source_id = _ROOT if scope == "root" else "$voice"
    voice = _voice_event(source_id, thread_id=None if scope == "root" else _ROOT)
    companions = (
        [_image_event(event_id="$image", thread_id=_ROOT, server_timestamp=_AT + 1)] if scope == "native-mixed" else []
    )
    transcript = f"{VOICE_PREFIX}@test_agent Count the crates"
    stt = AsyncMock(return_value=transcript)
    monkeypatch.setattr(voice_handler, "_handle_voice_message", stt)
    shown = await _interrupt(tmp_path, voice, *companions)
    assert shown.thread_id == _ROOT
    sources = (*[event.event_id for event in companions], source_id)
    stt.reset_mock()
    order: list[str | None] = []
    prompts: list[str] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        if ctx.reply_to_event_id == source_id:
            prompts.append(str(ctx.model_prompt))
        order.append(ctx.reply_to_event_id)
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-", debounce_ms=500 if companions else 0) as bot:
            bot.config.voice.enabled = True
            waiting = _observe_thread_wait(bot, monkeypatch)
            async with _pause_preparation(bot, monkeypatch, source_id, after_target=scope == "root"):
                follow_up = _follow_up("queue", sender=_USER if scope == "root" else _SECOND_USER)
                follow_up.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
                await _admit(bot, follow_up)
                await _wait_for(lambda: waiting.is_set() or _NEXT in order)
                assert not order
            await _settled(bot, *sources, _NEXT)
            stt.assert_not_awaited()
            assert order == [source_id, _NEXT]
            assert len(prompts) == 1
            assert "Count the crates" in prompts[0]
            record = await bot._turn_store.get_turn_record(source_id)
            assert record is not None
            assert record.source_event_ids == sources
            recovered = await bot.journal_principal().replies.load(shown.reply_id)
            assert recovered is not None
            assert recovered.state is rl.ReplyState.COMPLETED
            assert recovered.event_id == shown.event_id
            await _assert_idle(bot, _ROOT, *sources, _NEXT)


@pytest.mark.asyncio
async def test_replayed_room_submission_owns_the_captions_reply_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replayed top-level photo and its caption run before Queue text in the caption's thread."""
    photo = _image_event(event_id="$photo", server_timestamp=_AT + 1)
    photo.source["content"][SUBMISSION_CONTENT_KEY] = {"id": "inventory", "more": True}
    caption = _text_event(
        event_id=_ROOT,
        body="Count the boxes in the photo",
        server_timestamp=_AT + 2,
        submission={"id": "inventory", "more": False},
    )
    sources = (photo.event_id, caption.event_id)
    shown = await _interrupt(tmp_path, caption, photo)
    assert shown.thread_id == caption.event_id
    order: list[tuple[str | None, str | None]] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        order.append((ctx.reply_to_event_id, ctx.thread_id))
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-", debounce_ms=500) as bot:
            lifecycle = bot._response_runner.lifecycle_coordinator
            assert set(lifecycle.continued_replies) == set(sources)
            assert all(
                key is not None and key.thread_id == caption.event_id for key in lifecycle.continued_replies.values()
            )
            waiting = _observe_thread_wait(bot, monkeypatch)
            async with _pause_preparation(bot, monkeypatch, caption.event_id, after_target=True) as (turn, prepared):
                assert turn.coalescing_key.thread_id is None
                assert turn.handled_turn.source_event_ids == sources
                assert turn.claims[0].source_event_ids == frozenset(sources)
                assert prepared is not None
                assert prepared.target.resolved_thread_id == shown.thread_id
                assert prepared.target.reply_to_event_id == caption.event_id
                follow_up = _follow_up("queue", sender=_SECOND_USER)
                follow_up.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
                await _admit(bot, follow_up)
                await _wait_for(lambda: waiting.is_set() or bool(order))
                assert not order
            await _settled(bot, *sources, _NEXT)
            assert order == [(caption.event_id, shown.thread_id), (_NEXT, shown.thread_id)]
            recovered = await bot.journal_principal().replies.load(shown.reply_id)
            assert recovered is not None
            assert recovered.state is rl.ReplyState.COMPLETED
            assert recovered.event_id == shown.event_id
            await _assert_idle(bot, shown.thread_id, *sources, _NEXT)


async def _interrupt_approval_turn(path: Path, event: nio.RoomMessageText, *, in_place: bool) -> rl.Reply:
    interrupted = asyncio.Event()
    paused = replace(
        _paused(),
        session_id=create_session_id(_ROOM, _ROOT),
        toolkit_owners={("test_agent", "read_document"): "test_toolkit"},
    )

    async def approve_in_place(*_args: object, **_kwargs: object) -> str:
        context = get_tool_runtime_context()
        assert context is not None
        assert context.cli_approval_handler is not None
        cli_call = {"kind": "agent_cli", "call_id": "inner", "parent_bash_call_id": "bash"}
        await context.cli_approval_handler(replace(paused, cli_call=cli_call))
        interrupted.set()
        await asyncio.Event().wait()
        return "Never answered."

    try:
        async with _bot(path, "$before-", shutdown_intent=ORDERLY_SHUTDOWN) as bot:
            _configure_approval_test_transport(bot)
            runner = unwrap_extracted_collaborator(bot._response_runner)
            stream = _model_stream(AsyncMock(side_effect=approve_in_place)) if in_place else _pausing_stream(paused)
            with (
                patch_response_runner_module(
                    stream_agent_response=stream,
                    should_use_streaming=AsyncMock(return_value=False),
                    typing_indicator=_noop_typing,
                ),
                patch.object(type(runner.approvals), "_continue_entity_call", _resume_until_cancelled(interrupted)),
                patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))),
            ):
                await _admit(bot, _text_event(event_id=_ROOT, body="Inventory", server_timestamp=_AT), actionable=False)
                await seed_hydrated_conversation(bot, room_id=_ROOM, thread_id=_ROOT)
                await _admit(bot, event)
                bot.release_pending_turn_journal_replay()
                await asyncio.wait_for(interrupted.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
                principal = bot.journal_principal()
                shown = await principal.replies.for_sources((event.event_id,))
                assert shown is not None
                assert shown.thread_id == _ROOT
                assert shown.event_id is not None
                return shown
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_place", [False, True], ids=["resume-span", "approved-in-place"])
async def test_interrupted_approval_releases_to_replay_before_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    in_place: bool,
) -> None:
    """The journal must hand the source back to the original reply before later Queue text."""
    source = _text_event(event_id="$approval-turn", body="Read the document", thread_id=_ROOT, server_timestamp=_AT + 1)
    source.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
    shown = await _interrupt_approval_turn(tmp_path, source, in_place=in_place)
    order: list[str | None] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        order.append(ctx.reply_to_event_id)
        yield "An answer."

    try:
        with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
            async with _bot(tmp_path, "$after-") as bot:
                _configure_approval_test_transport(bot)
                principal = bot.journal_principal()
                continuation = await principal.approvals.approval_continuation_for_source(source.event_id)
                assert continuation is not None
                assert bot._response_runner.lifecycle_coordinator.approval_holds(_ROOM, _ROOT) == (
                    continuation.approval_id,
                )
                waiting = _observe_thread_wait(bot, monkeypatch)
                async with _pause_preparation(bot, monkeypatch, source.event_id, after_target=True) as (_, prepared):
                    assert prepared is not None
                    assert prepared.target.resolved_thread_id == _ROOT
                    assert await principal.approvals.approval_continuation_for_source(source.event_id) is None
                    last = await principal.replies.span(shown.last_span_id)
                    assert last is not None
                    expected = (
                        (rl.SpanKind.TURN, rl.SpanOutcome.LOST)
                        if in_place
                        else (
                            rl.SpanKind.APPROVAL_RESUME,
                            rl.SpanOutcome.RELEASED,
                        )
                    )
                    assert (last.kind, last.outcome) == expected
                    assert await principal.is_pending(source.event_id)
                    follow_up = _follow_up("queue", sender=_SECOND_USER)
                    follow_up.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
                    await _admit(bot, follow_up)
                    await _wait_for(lambda: waiting.is_set() or _NEXT in order)
                    assert not order
                await _settled(bot, source.event_id, _NEXT)
                assert order == [source.event_id, _NEXT]
                reply = await principal.replies.load(shown.reply_id)
                assert reply is not None
                assert reply.state is rl.ReplyState.COMPLETED
                assert reply.event_id == shown.event_id
                await _assert_idle(bot, _ROOT, source.event_id, _NEXT)
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
async def test_promoted_replayed_upload_prepares_before_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new caption promotes the old standalone upload to its existing reply thread."""
    upload = _image_event(event_id=_ROOT, server_timestamp=_AT + 1)
    caption = _text_event(event_id="$caption", body="Count the boxes", thread_id=_ROOT, server_timestamp=_AT + 2)
    caption.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
    shown = await _interrupt(tmp_path, upload)
    assert shown.thread_id == _ROOT
    order: list[str | None] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        order.append(ctx.reply_to_event_id)
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-", debounce_ms=500) as bot:
            assert set(bot._response_runner.lifecycle_coordinator.continued_replies) == {_ROOT}
            resolver = bot._conversation_resolver
            extract = resolver.extract_dispatch_context
            loading, resume = asyncio.Event(), asyncio.Event()

            async def pause(
                room: nio.MatrixRoom,
                event: DispatchEvent | MatrixMediaEvent,
                *,
                thread_id: str | None,
                payload_metadata: DispatchPayloadMetadata | None = None,
                requester_id: str | None = None,
            ) -> MessageContext:
                if event.event_id == caption.event_id:
                    assert thread_id == _ROOT
                    loading.set()
                    await resume.wait()
                return await extract(
                    room,
                    event,
                    thread_id=thread_id,
                    payload_metadata=payload_metadata,
                    requester_id=requester_id,
                )

            monkeypatch.setattr(resolver, "extract_dispatch_context", pause)
            waiting = _observe_thread_wait(bot, monkeypatch)
            await _admit(bot, caption)
            bot.release_pending_turn_journal_replay()
            try:
                await asyncio.wait_for(loading.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
                follow_up = _follow_up("queue", sender=_SECOND_USER)
                follow_up.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
                await _admit(bot, follow_up)
                await _wait_for(lambda: waiting.is_set() or bool(order))
                assert not order
            finally:
                resume.set()
            await _settled(bot, _ROOT, caption.event_id, _NEXT)
            record = await bot._turn_store.get_turn_record(caption.event_id)
            assert record is not None
            assert record.source_event_ids == (_ROOT, caption.event_id)
            assert order == [caption.event_id, _NEXT]
            recovered = await bot.journal_principal().replies.load(shown.reply_id)
            assert recovered is not None
            assert recovered.state is rl.ReplyState.COMPLETED
            assert recovered.event_id == shown.event_id
            await _assert_idle(bot, _ROOT, _ROOT, caption.event_id, _NEXT)


@pytest.mark.asyncio
async def test_managed_chatter_does_not_join_addressed_replay_follow_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later mention cannot carry an unmentioned managed message into a replay follow-up."""
    source = _text_event(event_id=_ROOT, body="Inventory", server_timestamp=_AT + 1)
    await _interrupt(tmp_path, source)
    router = "@mindroom_router:localhost"
    chatter = _text_event(event_id="$chatter", body="Nothing to do.", sender=router, thread_id=_ROOT)
    follow_up = _follow_up("queue", sender=router)
    follow_up.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
    order: list[str | None] = []

    async def stream(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        order.append(ctx.reply_to_event_id)
        yield "An answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _bot(tmp_path, "$after-") as bot:
            with_responder_access(bot.config, bot.agent_name, users=(_USER, router))
            waiting = _observe_thread_wait(bot, monkeypatch)
            async with _pause_preparation(bot, monkeypatch, _ROOT):
                await _admit(bot, chatter, follow_up)
                await asyncio.wait_for(waiting.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await _settled(bot, _ROOT, chatter.event_id, _NEXT)
            record = await bot._turn_store.get_turn_record(_NEXT)
            assert record is not None
            assert record.source_event_ids == (_NEXT,)
            assert order == [_ROOT, _NEXT]
            await _assert_idle(bot, _ROOT, _ROOT, chatter.event_id, _NEXT)


class _AddressedAskDroppedError(AssertionError):
    """Replay settled ASK without its addressed bot answering."""


class _QueueFollowAnsweredTwiceError(AssertionError):
    """Replay completed two replies crediting the same Queue follow-up."""


_ASK, _PEER, _FOLLOW = "$ask", "$peer", "$follow"
_PEER_BOT = "@mindroom_peer:localhost"


@asynccontextmanager
async def _replay_pair(config: Config) -> AsyncIterator[tuple[AgentBot, AgentBot]]:
    """Open two responder principals on the same durable journal."""
    runtime = ready_runtime(config, runtime_paths_for(config))
    bots = []
    for name, user_id in (("test_agent", _BOT), ("peer", _PEER_BOT)):
        user = AgentMatrixUser(agent_name=name, display_name=name, password=TEST_PASSWORD, user_id=user_id)
        bot = make_test_agent_bot(user, rooms=[_ROOM], orchestrator=runtime)
        bot.client = make_matrix_client_mock(user_id=user_id)
        bot.client.rooms[_ROOM] = _matrix_room(_ROOM, user_id, user_ids=(_USER, _BOT, _PEER_BOT))
        unique_room_send_responses(bot.client, prefix=f"${name}-")
        bots.append(bot)
    journal = runtime._open_journal
    assert journal is not None
    try:
        await bots[0]._journal_store.load_approval_signals()
        for bot in bots:
            await bot._take_over_replies()
        yield bots[0], bots[1]
    finally:
        try:
            await asyncio.gather(*(bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN) for bot in bots))
        finally:
            await journal.close()


def _hold_replay_gate(
    bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    drain: asyncio.Event,
    release_peer: asyncio.Event,
) -> set[str]:
    """Observe real callback completion while controlling when the gate and PEER may run."""
    ready: set[str] = set()
    callbacks = bot._journal_dispatcher.callbacks
    run_gate = bot._coalescing_gate._drain_gate

    async def on_message(room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        if event.event_id == _PEER:
            await release_peer.wait()
        result = await callbacks.on_message(room, event)
        ready.add(event.event_id)
        return result

    async def drain_gate(*args: object) -> None:
        await drain.wait()
        await run_gate(*args)

    monkeypatch.setattr(bot._journal_dispatcher, "callbacks", replace(callbacks, on_message=on_message))
    monkeypatch.setattr(bot._coalescing_gate, "_drain_gate", drain_gate)
    return ready


async def _completed_sources(bot: AgentBot, source: str) -> tuple[str, ...]:
    replies = bot.journal_principal().replies
    reply = await replies.for_sources((source,))
    if reply is None:
        return ()
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id is not None
    [span] = [span for span in await replies.spans(reply.reply_id) if source in span.sources.logical_source_event_ids]
    assert span.outcome is rl.SpanOutcome.COMPLETED
    return span.sources.logical_source_event_ids


def _hold_replay_output(
    monkeypatch: pytest.MonkeyPatch,
    publish: asyncio.Event,
    policy_type: type[TurnPolicy],
) -> set[str]:
    decisions: set[str] = set()
    plan_turn = policy_type.plan_turn
    send_placeholder = ResponseRunner._send_placeholder

    async def observe_plan(
        policy: TurnPolicy,
        room: nio.MatrixRoom,
        dispatch: PreparedDispatch,
        **kwargs: object,
    ) -> DispatchPlan:
        plan = await plan_turn(policy, room, dispatch, **kwargs)
        if dispatch.envelope.source_event_id == _FOLLOW:
            decisions.add(dispatch.envelope.agent_name)
        return plan

    async def hold_placeholder(runner: ResponseRunner, *args: object, **kwargs: object) -> str | None:
        await publish.wait()
        return await send_placeholder(runner, *args, **kwargs)

    monkeypatch.setattr(policy_type, "plan_turn", observe_plan)
    monkeypatch.setattr(ResponseRunner, "_send_placeholder", hold_placeholder)
    return decisions


async def _replay_pending_pair(
    bots: tuple[AgentBot, AgentBot],
    monkeypatch: pytest.MonkeyPatch,
    *,
    late_peer: bool,
) -> None:
    run_a, run_b, release_peer, publish = (asyncio.Event() for _ in range(4))
    a, b = bots
    sources = (_ASK, _PEER, _FOLLOW)
    for bot in bots:
        for source in sources:
            assert await bot.journal_principal().is_pending(source)
            assert await bot.journal_principal().replies.for_sources((source,)) is None
    a_ready = _hold_replay_gate(a, monkeypatch, run_a, release_peer)
    b_ready = _hold_replay_gate(b, monkeypatch, run_b, release_peer)
    decisions = _hold_replay_output(monkeypatch, publish, type(a._turn_policy))
    try:
        for bot in bots:
            bot.release_pending_turn_journal_replay()
        if late_peer:
            # PEER is journaled, but not in A's ready queue when A handles ASK.
            await _wait_for(lambda: _ASK in a_ready)
            publish.set()
            run_a.set()
            await _settled(a, _ASK)
        release_peer.set()
        await _wait_for(lambda: all(source in a_ready and source in b_ready for source in sources))
        run_a.set()
        run_b.set()
        if not late_peer:
            # Keep both placeholders off Matrix until FOLLOW has a plan or was dropped.
            await _wait_for(
                lambda: all(
                    bot.agent_name in decisions or not bot._coalescing_gate._gate_owns_source_event(_FOLLOW)
                    for bot in bots
                ),
            )
        publish.set()
        for bot in bots:
            await _settled(bot, *sources)
            await _assert_idle(bot, _ROOT, *sources)
    finally:
        for barrier in (run_a, run_b, release_peer, publish):
            barrier.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schedule",
    [
        pytest.param(
            "peer-not-ready",
            marks=pytest.mark.xfail(strict=True, raises=_AddressedAskDroppedError, reason="#3631: ASK dropped"),
        ),
        pytest.param(
            "all-ready",
            marks=pytest.mark.xfail(
                strict=True,
                raises=_QueueFollowAnsweredTwiceError,
                reason="#3631: duplicate FOLLOW",
            ),
        ),
        "addressed-follow",
    ],
)
async def test_restart_preserves_addressed_ask_and_answers_queue_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    schedule: str,
) -> None:
    """An addressed ASK survives replay, and one queued follow-up cannot get two replies."""
    config = _make_config(tmp_path, debounce_ms=0, other_agent_names=("peer",))
    for name, agent in config.agents.items():
        with_responder_access(config, name, users=(_USER,))
        agent.rooms = [_ROOM]
        agent.thread_mode = "thread"
    root = _text_event(event_id=_ROOT, body="Inventory", server_timestamp=_AT)
    ask = _text_event(event_id=_ASK, body="Count crates", thread_id=_ROOT, server_timestamp=_AT + 1)
    peer = _text_event(event_id=_PEER, body="Check pallets", thread_id=_ROOT, server_timestamp=_AT + 2)
    follow = _text_event(event_id=_FOLLOW, body="Check bins", thread_id=_ROOT, server_timestamp=_AT + 3)
    ask.source["content"]["m.mentions"] = {"user_ids": [_BOT]}
    peer.source["content"]["m.mentions"] = {"user_ids": [_PEER_BOT]}
    follow.source["content"][MID_TURN_MODE_KEY] = "queue"
    if schedule == "addressed-follow":
        follow.source["content"]["m.mentions"] = {"user_ids": [_PEER_BOT]}
    async with _replay_pair(config) as before:
        for bot in before:
            await _admit(bot, root, actionable=False)
            await seed_hydrated_conversation(bot, room_id=_ROOM, thread_id=_ROOT)
            await _admit(bot, ask, peer, follow)
            bot.client.room_send.assert_not_awaited()

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "An inventory answer."

    with patch_response_runner_module(stream_agent_response=stream, typing_indicator=_noop_typing):
        async with _replay_pair(config) as bots:
            late_peer = schedule == "peer-not-ready"
            await _replay_pending_pair(bots, monkeypatch, late_peer=late_peer)
            a, b = bots
            a_ask = await _completed_sources(a, _ASK)
            assert not await _completed_sources(b, _ASK)
            assert not await _completed_sources(a, _PEER)
            assert _PEER in await _completed_sources(b, _PEER)
            a_follow, b_follow = await _completed_sources(a, _FOLLOW), await _completed_sources(b, _FOLLOW)
            if late_peer and not a_ask and not a_follow and b_follow == (_PEER, _FOLLOW):
                raise _AddressedAskDroppedError(a_ask, b_follow)
            assert a_ask == (_ASK,)
            if schedule == "all-ready" and a_follow == (_FOLLOW,) and b_follow == (_PEER, _FOLLOW):
                raise _QueueFollowAnsweredTwiceError(a_follow, b_follow)
            assert bool(a_follow) != bool(b_follow), (a_follow, b_follow)
            if schedule == "addressed-follow":
                assert b_follow
