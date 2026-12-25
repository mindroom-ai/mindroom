"""Requester waits through the Matrix turn dispatcher."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.llm.messages import system_text
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE
from tests import test_event_journal_store as journal_tests
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.journal_helpers import admit_dispatch_event
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _new_bot,
    _send_goal,
    _stop,
    _turn,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.goals import Goal, GoalStore
    from mindroom.reply_turn.request import ResponseRequest
    from tests.fakes.scripted_model import ScriptStep
    from tests.test_reply_endings_characterization import _Turn


async def _start_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *intervening: list[ScriptStep],
    question: str = "Which region should I check?",
) -> tuple[_Turn, Goal]:
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                answer(question),
                *intervening,
                calls(tool_call("complete_goal", "done", status="achieved")),
                answer("Checked Europe."),
            ],
        },
    )
    if question.startswith("```interactive"):
        _serve_sent_question(turn)
    await _send_goal(turn, 0, "/goal check deployment")
    waiting = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert waiting
    assert waiting.waiting_for_requester
    assert waiting.reason == "Need the region"
    return turn, waiting


@pytest.mark.asyncio
async def test_goal_waits_for_requesters_next_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A native wait delivers the question, then ordinary Matrix ingress continues the same goal."""
    turn, waiting = await _start_requester_wait(tmp_path, monkeypatch)
    goals = turn.bot.journal_principal().goals
    assert "Which region should I check?" in turn.homeserver.bodies[-1]
    await _send_goal(turn, 1, "/goal")
    assert "waiting for requester reply" in turn.homeserver.bodies[-1]
    assert "Reason: Need the region" in turn.homeserver.bodies[-1]
    assert await goals.get(_ROOM, _SOURCE) == waiting
    await _send_goal(turn, 2, "Europe")
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed
    assert completed.goal_id == waiting.goal_id
    assert (completed.status, completed.outcome, completed.auto_wake_count) == ("completed", "achieved", 0)
    first, _, continued, _ = turn.models["default"].requests
    assert "check deployment" in goal_context(continued.messages)
    assert "Europe" in " ".join(message.get_content_string() for message in continued.messages)
    assert system_text(first.messages) == system_text(continued.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reaction", "other_user", "restarting"),
    [
        pytest.param(False, False, False, id="typed"),
        pytest.param(True, False, False, id="reaction"),
        pytest.param(True, True, False, id="other-user"),
        pytest.param(False, False, True, id="typed-replay"),
        pytest.param(True, False, True, id="reaction-replay"),
    ],
)
async def test_selection_answers_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reaction: bool,
    other_user: bool,
    restarting: bool,
) -> None:
    """A selected option is an answer from its actual author, even after acknowledgement recovery."""
    question = '```interactive\n{"question":"Which region?","options":[{"emoji":"✅","label":"Europe"}]}\n```'
    turn, waiting = await _start_requester_wait(
        tmp_path,
        monkeypatch,
        *([answer("Noted.")] if other_user else []),
        question=question,
    )
    question_id = (await turn.reply()).event_id
    assert question_id is not None
    reached = asyncio.Event()

    async def block_admission(_store: GoalStore, request: ResponseRequest, **_kwargs: object) -> None:
        assert request.interactive_span_id is not None
        reached.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as startup:
        if restarting:
            startup.setattr("mindroom.response_runner.admit_goal", block_admission)
        await _dispatch_selection(turn, question_id, reaction=reaction, other_user=other_user)
        if restarting:
            await turn.bot._coalescing_gate.drain_all()
            await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            turn.runner.inbox.begin_process_shutdown()
            assert await turn.runner.inbox.finish_process_shutdown_recovery(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
            assert await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE) == waiting

    bot = turn.bot
    if restarting:
        bot = _new_bot(tmp_path, direct_response_admission=False)
        bot.client = turn.bot.client
        bot._journal_dispatcher.room_for_id = turn.bot._journal_dispatcher.room_for_id
        await bot._reply_runtime.start()
        await bot._journal_dispatcher.drain_once()
    await drain_coalescing(bot)
    principal = bot.journal_principal()
    if restarting:
        reply = await principal.replies.for_sources(("$selection",))
        assert reply is not None
        interrupted, replay = await principal.replies.spans(reply.reply_id)
        assert interrupted.outcome in rl.RESTART_INTERRUPTED_OUTCOMES
        assert replay.kind is rl.SpanKind.REPLAY

    saved = await principal.goals.get(_ROOM, _SOURCE)
    assert saved is not None
    assert (saved.goal_id, saved.auto_wake_count) == (waiting.goal_id, waiting.auto_wake_count)
    assert saved.status == ("waiting" if other_user else "completed")
    selection_request = turn.models["default"].requests[2]
    assert "selected_option" in " ".join(message.get_content_string() for message in selection_request.messages)
    assert ("check deployment" in goal_context(selection_request.messages)) is not other_user


def _serve_sent_question(turn: _Turn) -> None:
    """Let the outbox read the exact event and edit it sent so it can project the question."""
    client = turn.bot.client
    assert client is not None

    sent: dict[str, nio.RoomGetEventResponse] = {}

    async def send(
        *,
        room_id: str,
        message_type: str,
        content: dict[str, object],
        tx_id: str | None = None,
        **kwargs: object,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        result = await turn.homeserver.room_send(
            room_id=room_id,
            message_type=message_type,
            content=content,
            tx_id=tx_id,
            **kwargs,
        )
        if isinstance(result, nio.RoomSendResponse) and message_type == "m.room.message":
            response = nio.RoomGetEventResponse.from_dict(
                {
                    "type": message_type,
                    "room_id": room_id,
                    "event_id": result.event_id,
                    "sender": client.user_id,
                    "origin_server_ts": len(sent) + 4,
                    "content": content,
                },
            )
            assert isinstance(response, nio.RoomGetEventResponse)
            sent.setdefault(result.event_id, response)
        return result

    fallback = client.room_get_event

    async def read(room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        return sent[event_id] if event_id in sent else await fallback(room_id, event_id)

    client.room_send = AsyncMock(side_effect=send)
    client.room_get_event = AsyncMock(side_effect=read)


async def _dispatch_selection(turn: _Turn, question_id: str, *, reaction: bool, other_user: bool) -> None:
    bot = turn.bot
    assert bot.client is not None
    room = bot.client.rooms[_ROOM]
    sender = "@other:localhost" if other_user else _REQUESTER
    room.add_member(sender, sender, None)
    if not reaction:
        await _dispatch_room_message(
            turn,
            "$selection",
            10,
            {"msgtype": "m.text", "body": "1", "m.relates_to": {"rel_type": "m.thread", "event_id": _SOURCE}},
            sender=sender,
        )
        return
    event = nio.Event.parse_event(
        {
            "type": "m.reaction",
            "sender": sender,
            "room_id": _ROOM,
            "event_id": "$selection",
            "origin_server_ts": 10,
            "content": {"m.relates_to": {"event_id": question_id, "rel_type": "m.annotation", "key": "✅"}},
        },
    )
    assert isinstance(event, nio.ReactionEvent)
    dispatcher = bot._journal_dispatcher
    await admit_dispatch_event(dispatcher, room, event, EventKind.REACTION, EventClass.ACTIONABLE)
    await dispatcher.drain_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "scenario"),
    [(False, "fresh"), (True, "fresh"), (False, "stale"), (False, "other-author")],
)
async def test_routed_room_reply_to_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    team: bool,
    scenario: str,
) -> None:
    """A routed answer must still be the requester's own fresh reply."""
    fresh = scenario == "fresh"
    steps = (
        [calls(tool_call("complete_goal", "done", status="achieved")), answer("Checked Europe.")]
        if fresh
        else [answer("Noted.")]
    )
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": steps}, team=team)
    bot = turn.bot
    owner = bot.matrix_id.full_id
    for agent in bot.config.agents.values():
        agent.thread_mode = "room"
    assert bot.client is not None
    room = bot.client.rooms[_ROOM]
    for user in (_REQUESTER, owner, "@mindroom_writer:localhost", "@mindroom_checker:localhost"):
        room.add_member(user, user, None)
    goals = bot.journal_principal().goals
    goal = await goals.start(
        _ROOM,
        None,
        owner_entity="check_team" if team else "general",
        owner_entity_kind="team" if team else "agent",
        requester_id=_REQUESTER,
        objective="check deployment",
        invocation="$task",
        reply_id="asking",
    )
    assert goal is not None
    route_ts = time.time_ns() // 1_000_000 + 60_000 if scenario == "stale" else 10
    original = {
        "type": "m.room.message",
        "sender": "@other:localhost" if scenario == "other-author" else _REQUESTER,
        "room_id": _ROOM,
        "event_id": "$europe",
        "origin_server_ts": route_ts - 1,
        "content": {"msgtype": "m.text", "body": "Europe"},
    }
    dispatcher = bot._journal_dispatcher
    if scenario == "stale":
        await journal_tests.admit(
            bot.orchestrator.event_journal_store().principal("writer@@mindroom_writer:localhost"),
            "$europe",
            room_id=_ROOM,
            ts=route_ts - 1,
            sender=_REQUESTER,
            event_class=EventClass.CONTEXT_ONLY,
        )
    waiting = await goals.change(goal, "wait_requester", "Need the region")
    assert waiting is not None
    await admit_dispatch_event(
        dispatcher,
        room,
        nio.Event.parse_event(original),
        EventKind.MESSAGE,
        EventClass.CONTEXT_ONLY,
    )
    bot.client._send.return_value = RawRoomEventResponse.from_dict(original, _ROOM)
    route = nio.Event.parse_event(
        {
            "type": ROUTE_EVENT_TYPE,
            "sender": "@mindroom_writer:localhost",
            "room_id": _ROOM,
            "event_id": "$route",
            "origin_server_ts": route_ts,
            "content": {
                ROUTE_EVENT_TYPE: {"entity": owner, "event_ids": ["$europe"]},
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                ORIGINAL_SENDER_KEY: _REQUESTER,
                "body": "Europe",
            },
        },
    )
    await admit_dispatch_event(dispatcher, room, route, EventKind.ROUTE, EventClass.ACTIONABLE)
    await dispatcher.drain_once()
    await drain_coalescing(bot)
    saved = await goals.get(_ROOM, None)
    assert saved is not None
    assert (saved.goal_id, saved.status) == (waiting.goal_id, "completed" if fresh else "waiting")
    assert ("check deployment" in goal_context(turn.models["default"].requests[0].messages)) is fresh


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_restart_uses_original_answer_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stale: bool,
) -> None:
    """Restart preserves a fresh answer but cannot freshen a pre-wait source."""
    turn, waiting = await _start_requester_wait(tmp_path, monkeypatch, *([answer("Noted.")] if stale else []))
    goals = turn.bot.journal_principal().goals
    reached = asyncio.Event()

    async def block_admission(*_args: object, **_kwargs: object) -> None:
        reached.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as startup:
        startup.setattr("mindroom.response_runner.admit_goal", block_admission)
        await _dispatch_room_message(
            turn,
            "$europe",
            time.time_ns() // 1_000_000 + 60_000 if stale else 10,
            {"msgtype": "m.text", "body": "Europe", "m.relates_to": {"rel_type": "m.thread", "event_id": _SOURCE}},
        )
        # Flush the gate without draining the blocked runner.
        await turn.bot._coalescing_gate.drain_all()
        await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        turn.runner.inbox.begin_process_shutdown()
        assert await turn.runner.inbox.finish_process_shutdown_recovery(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
    assert await goals.get(_ROOM, _SOURCE) == waiting
    if stale:
        # The reply was interrupted before a later wait and still owes an ordinary answer on replay.
        active = await goals.change(waiting, "resume")
        assert active is not None
        waiting = await goals.change(active, "wait_requester", "Ask again")
        assert waiting is not None

    replacement = _new_bot(tmp_path, direct_response_admission=False)
    replacement.client = turn.bot.client
    replacement._journal_dispatcher.room_for_id = turn.bot._journal_dispatcher.room_for_id
    await replacement._reply_runtime.start()
    await replacement._journal_dispatcher.drain_once()
    await drain_coalescing(replacement)
    replies = replacement.journal_principal().replies
    reply = await replies.for_sources(("$europe",))
    assert reply is not None
    assert [span.kind for span in await replies.spans(reply.reply_id)] == [rl.SpanKind.TURN, rl.SpanKind.REPLAY]
    saved = await goals.get(_ROOM, _SOURCE)
    assert saved is not None
    assert (saved.goal_id, saved.status) == (waiting.goal_id, "waiting" if stale else "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "final_answer", "expected"),
    [
        pytest.param(False, None, ("paused", "budget_limit"), id="agent-budget"),
        pytest.param(True, None, ("paused", "budget_limit"), id="team-budget"),
        pytest.param(True, "NO_REPLY", ("paused", "empty_replies"), id="team-no-reply"),
        pytest.param(True, "Which region?", ("waiting", "Need the region"), id="team-question"),
    ],
)
async def test_requester_wait_requires_a_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team: bool,
    final_answer: str | None,
    expected: tuple[str, str],
) -> None:
    """Neither a tool-only reply at the cap nor a formatted NO_REPLY can leave a requester wait."""
    steps = [calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True))]
    if final_answer is not None:
        steps.append(answer(final_answer))
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": steps}, team=team)
    if final_answer is None:
        turn.bot.config.defaults.max_model_calls_per_turn = 1
    if team:
        assert turn.bot.client is not None
        room = turn.bot.client.rooms[_ROOM]
        for user in (
            _REQUESTER,
            turn.bot.matrix_id.full_id,
            "@mindroom_writer:localhost",
            "@mindroom_checker:localhost",
        ):
            room.add_member(user, user, None)
        await _dispatch_room_message(
            turn,
            _SOURCE,
            2,
            {
                "msgtype": "m.text",
                "body": "/goal check deployment",
                "m.mentions": {"user_ids": [turn.bot.matrix_id.full_id]},
            },
        )
        await drain_coalescing(turn.bot)
    else:
        await _send_goal(turn, 0, "/goal check deployment")
    assert len(turn.models["default"].requests) == len(steps)
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal is not None
    assert (goal.status, goal.reason) == expected
    assert goal.waiting_for_requester is (expected[0] == "waiting")


@pytest.mark.asyncio
async def test_permanently_refused_question_pauses_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A question owed by the outbox can still keep its wait until recovery rules out delivery."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                answer("Which region?"),
            ],
        },
    )
    turn.homeserver.fail_completed = 1
    await _send_goal(turn, 0, "/goal check deployment")
    principal = turn.bot.journal_principal()
    waiting = await principal.goals.get(_ROOM, _SOURCE)
    assert waiting is not None
    assert waiting.waiting_for_requester
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is None

    await principal.record_permanent_matrix_delivery_failure(
        delivery_id=final.delivery_id,
        stage=final.stage,
        reason="Matrix permanently refused the question",
    )

    paused = await principal.goals.get(_ROOM, _SOURCE)
    assert paused is not None
    assert (paused.status, paused.reason, paused.requester_wait_after_receipt) == ("paused", "turn_error", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["/goal pause", "Stop"])
async def test_halt_overrides_wait_for_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
) -> None:
    """Manual pause and the reply's Stop both leave a hard pause, even after the answer arrives."""
    turn, waiting = await _start_requester_wait(tmp_path, monkeypatch, answer("Noted."))
    goals = turn.bot.journal_principal().goals
    if control == "Stop":
        assert await _stop(turn)
    else:
        await _send_goal(turn, 1, control)
    paused = await goals.get(_ROOM, _SOURCE)
    assert paused
    assert (paused.status, paused.reason) == (
        "paused",
        "stopped_by_user" if control == "Stop" else "user_paused",
    )
    await _send_goal(turn, 2, "Europe")
    assert await goals.get(_ROOM, _SOURCE) == paused
    assert "check deployment" not in goal_context(turn.models["default"].requests[-1].messages)
    await _send_goal(turn, 3, "/goal resume")
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed
    assert (completed.goal_id, completed.status) == (waiting.goal_id, "completed")
