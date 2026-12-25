"""Requester waits through the Matrix turn dispatcher."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.goals import GoalStore
from mindroom.event_journal.models import EventClass, EventKind, SemanticConsumer
from mindroom.event_journal.replies import PreparedReplyRow, ReplyRowRequest
from mindroom.llm.messages import system_text
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE
from mindroom.owner_run_options import restore_owner_run
from mindroom.reply_presentation import Presentation, Segment
from mindroom.reply_scope import terminal_write
from tests import test_event_journal_store as journal_tests
from tests.bot_helpers import dispatch_reaction_durably
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.journal_helpers import admit_dispatch_event
from tests.reply_span_helpers import reply_span
from tests.scripted_agent_helpers import stored_runs
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _blocks,
    _dispatch_room_message,
    _new_bot,
    _send_goal,
    _turn,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.goals import Goal
    from mindroom.goal_rules import Action, Outcome
    from tests.fakes.scripted_model import ScriptStep
    from tests.test_reply_endings_characterization import _Turn


async def _start_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *intervening: list[ScriptStep],
) -> tuple[_Turn, Goal]:
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                answer("Which region should I check?"),
                *intervening,
                calls(tool_call("complete_goal", "done", status="achieved")),
                answer("Checked Europe."),
            ],
        },
    )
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
async def test_requester_wait_survives_declined_participation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambient remark leaves the wait intact, but an answer approved by the judge continues it."""
    turn, waiting = await _start_requester_wait(
        tmp_path,
        monkeypatch,
        answer('{"action":"stay_silent","reason":"The requester is talking to the other human."}'),
        answer('{"action":"respond","reason":"The requester answered the question."}'),
    )
    bot = turn.bot
    bot.config.defaults.participation = ParticipationConfig(debounce_seconds=0)
    assert bot.client is not None
    other = "@second:localhost"
    bot.client.rooms[_ROOM].add_member(other, "Second human", None)
    thread = {"rel_type": "m.thread", "event_id": _SOURCE, "m.in_reply_to": {"event_id": _SOURCE}}
    # Include a prior agent message distinct from the fake homeserver's delivery observations.
    for event_id, sender, body in (
        ("$prior-agent", bot.matrix_id.full_id, "Which region should I check?"),
        ("$other", other, "Lunch is ready."),
    ):
        await _dispatch_room_message(
            turn,
            event_id,
            3,
            {"msgtype": "m.text", "body": body, "m.relates_to": thread},
            sender=sender,
            event_class=EventClass.CONTEXT_ONLY,
        )

    writes = len(turn.homeserver.writes)
    await _send_goal(turn, 2, "Thanks, be right there.")
    model = turn.models["default"]
    assert [request.tool_choice for request in model.requests[2:]] == ["none"]
    assert len(turn.homeserver.writes) == writes
    goals = bot.journal_principal().goals
    assert await goals.get(_ROOM, _SOURCE) == waiting
    assert await goals.change(waiting, "wake", reply_id="scheduled-check") is None

    await _send_goal(turn, 3, "Europe is the region to check.")
    judgment, continued, _ = model.requests[3:]
    assert judgment.tool_choice == "none"
    assert "check deployment" in goal_context(continued.messages)
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed is not None
    assert (completed.goal_id, completed.status, completed.auto_wake_count) == (waiting.goal_id, "completed", 0)


@pytest.mark.asyncio
async def test_restart_pauses_wait_committed_before_the_native_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The journal wait survives the crash, but no successful native call was checkpointed."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True))]},
    )
    reached = asyncio.Event()
    change = GoalStore.change

    async def interrupt_after_commit(
        store: GoalStore,
        goal: Goal,
        action: Action,
        text: str = "",
        *,
        outcome: Outcome | None = None,
    ) -> Goal | None:
        assert action == "wait_requester"
        waiting = await change(store, goal, action, text, outcome=outcome)
        assert waiting is not None
        assert waiting.waiting_for_requester
        reached.set()
        await asyncio.Event().wait()
        return waiting

    with monkeypatch.context() as startup:
        startup.setattr(GoalStore, "change", interrupt_after_commit)
        await _dispatch_room_message(turn, _SOURCE, 2, {"msgtype": "m.text", "body": "/goal check deployment"})
        await turn.bot._coalescing_gate.drain_all()
        await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        turn.runner.inbox.begin_process_shutdown()
        await turn.runner.inbox.finish_process_shutdown(timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    before = await turn.reply()
    goals = turn.bot.journal_principal().goals
    waiting = await goals.get(_ROOM, _SOURCE)
    assert waiting is not None
    assert waiting.waiting_for_requester
    assert await turn.pending()
    record = await turn.bot._turn_store.get_turn_record(_SOURCE)
    assert record is not None
    assert record.conversation_target is not None
    [run] = stored_runs(turn.bot.config, turn.bot.runtime_paths, record.conversation_target.session_id)
    owner = restore_owner_run(run)
    assert owner is not None
    assert not owner.fulfilled
    assert owner.goal_id == waiting.goal_id

    replacement = _new_bot(tmp_path, direct_response_admission=False)
    replacement.client = turn.bot.client
    replacement._journal_dispatcher.room_for_id = turn.bot._journal_dispatcher.room_for_id
    await replacement._reply_runtime.start()
    await replacement._journal_dispatcher.drain_once()
    await drain_coalescing(replacement)

    principal = replacement.journal_principal()
    paused = await principal.goals.get(_ROOM, _SOURCE)
    assert paused is not None
    assert (paused.goal_id, paused.revision, paused.auto_wake_count) == (
        waiting.goal_id,
        waiting.revision + 1,
        waiting.auto_wake_count,
    )
    assert (paused.status, paused.reason, paused.requester_wait_after_receipt) == ("paused", "turn_error", None)
    assert len(turn.models["default"].requests) == 1
    assert "Goal paused after an interruption before its question. Use /goal resume." in turn.homeserver.bodies[-1]
    after = await principal.replies.for_sources((_SOURCE,))
    assert after is not None
    assert after.event_id == before.event_id
    assert after.state is rl.ReplyState.COMPLETED
    assert not await principal.is_pending(_SOURCE)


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
    principal = turn.bot.journal_principal()
    goals = principal.goals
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
        await turn.runner.inbox.finish_process_shutdown(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
    assert await goals.get(_ROOM, _SOURCE) == waiting
    if stale:
        # The reply was interrupted before a later wait and still owes an ordinary answer on replay.
        active = await goals.change(waiting, "resume")
        assert active is not None
        assert (await turn.reply()).state is rl.ReplyState.COMPLETED
        assert await goals.change(active, "wait_requester", "Too late") is None
        paused = await goals.change(active, "pause", "user_paused")
        assert paused is not None
        async with reply_span(
            principal,
            source_event_id="$ask-again",
            room_id=_ROOM,
            thread_id=_SOURCE,
            runtime=turn.bot._reply_runtime,
        ) as later:
            active = await goals.change(paused, "resume", reply_id=later.reply_id)
            assert active is not None
            waiting = await goals.change(active, "wait_requester", "Ask again")
            assert waiting is not None
            question = "Which environment?"
            shown = Presentation(segments=(Segment(kind="answer", text=question, span_id=later.span_id),))
            write = terminal_write(later, shown, state=rl.ReplyState.COMPLETED)
            assert await principal.enqueue_reply_row(
                ReplyRowRequest(later.reply_id, later.span_id, write.decide, stage=rl.WriteStage.FINAL),
                PreparedReplyRow(payload={"msgtype": "m.text", "body": question}),
            )
        assert await principal.claim_matrix_delivery(delivery_id="$ask-again", stage=rl.WriteStage.FINAL)
        await principal.acknowledge_matrix_delivery(
            delivery_id="$ask-again",
            stage=rl.WriteStage.FINAL,
            event_id="$later-question",
            delivered_projections=(),
        )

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
@pytest.mark.parametrize("edited", ["Use the staging deployment", "/goal", "", "/goal another task"])
async def test_edit_of_live_requester_wait_pauses_lost_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edited: str,
) -> None:
    """Regenerating a follow-up cannot leave the goal waiting for a question the edit discarded."""
    asking = asyncio.Event()
    turn, earlier = await _start_requester_wait(
        tmp_path,
        monkeypatch,
        calls(tool_call("wait_goal", "ask-again", reason="Need the environment", requester_only=True)),
        [_blocks(asking)],
        answer("Noted."),  # On a regression the edit runs as an ordinary reply.
    )
    principal = turn.bot.journal_principal()
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        tasks.create_task(_send_goal(turn, 1, "Europe"))
        await asking.wait()
        reply = await principal.replies.for_sources(("$msg1",))
        waiting = await principal.goals.get(_ROOM, _SOURCE)
        assert reply is not None
        assert reply.running
        assert waiting is not None
        assert waiting.waiting_for_requester
        assert waiting.goal_id == earlier.goal_id
        assert waiting.bound_reply_id == reply.reply_id
        await _dispatch_room_message(
            turn,
            "$answer-edit",
            4,
            {
                "msgtype": "m.text",
                "body": f"* {edited}",
                "m.new_content": {"msgtype": "m.text", "body": edited},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$msg1"},
            },
        )
    await drain_coalescing(turn.bot)
    paused = await principal.goals.get(_ROOM, _SOURCE)
    assert paused is not None
    assert (paused.goal_id, paused.revision, paused.status, paused.reason) == (
        waiting.goal_id,
        waiting.revision + 1,
        "paused",
        "turn_error",
    )
    assert paused.requester_wait_after_receipt is None
    assert "Use /goal resume" in turn.homeserver.bodies[-1]
    assert len(turn.models["default"].requests) == 4


async def _leave_claimed_stop(turn: _Turn, room: nio.MatrixRoom, stop: nio.ReactionEvent) -> None:
    """Leave the reaction where shutdown would: claimed, but not yet applied to the reply."""
    dispatcher = turn.bot._journal_dispatcher
    await dispatcher.drain_once()  # Finish the starting message's dispatch before admitting the Stop.
    await admit_dispatch_event(dispatcher, room, stop, EventKind.REACTION, EventClass.ACTIONABLE)
    claimed = await dispatcher.store.claim_semantic_consumer(stop.event_id, SemanticConsumer.STOP_REACTION)
    assert claimed is SemanticConsumer.STOP_REACTION


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["/goal pause", "Stop", "replayed-stop"])
async def test_halt_overrides_wait_for_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
) -> None:
    """Manual pause and the reply's Stop both leave a hard pause, even after the answer arrives."""
    if control != "/goal pause":
        asking, release_question = asyncio.Event(), asyncio.Event()
        turn = await _turn(
            tmp_path,
            monkeypatch,
            streaming=False,
            seed_source=False,
            scripts={
                "default": [
                    calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                    [_blocks(asking, release_question), *answer("Which region should I check?")],
                    answer("Noted."),
                    calls(tool_call("complete_goal", "done", status="achieved")),
                    answer("Checked Europe."),
                ],
            },
        )
        principal = turn.bot.journal_principal()
        goals = principal.goals
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
            tasks.create_task(_send_goal(turn, 0, "/goal check deployment"))
            await asking.wait()
            reply = await turn.reply()
            waiting = await goals.get(_ROOM, _SOURCE)
            assert waiting is not None
            assert waiting.waiting_for_requester
            assert waiting.bound_reply_id == reply.reply_id
            assert reply.running
            assert reply.event_id is not None
            assert await turn.bot._delivery_gateway.accepts_reply_stop(reply.event_id, _ROOM)
            assert turn.bot.client is not None
            stop = nio.ReactionEvent.from_dict(
                {
                    "type": "m.reaction",
                    "sender": _REQUESTER,
                    "event_id": "$stop",
                    "room_id": _ROOM,
                    "origin_server_ts": 3,
                    "content": {"m.relates_to": {"event_id": reply.event_id, "rel_type": "m.annotation", "key": "🛑"}},
                },
            )
            room = turn.bot.client.rooms[_ROOM]
            if control == "replayed-stop":
                await _leave_claimed_stop(turn, room, stop)
                release_question.set()
            else:
                await dispatch_reaction_durably(turn.bot, room, stop)
        if control == "replayed-stop":
            answered = await turn.reply()
            assert answered.state is rl.ReplyState.COMPLETED
            assert await goals.get(_ROOM, _SOURCE) == waiting
            assert not await principal.replies.accepts_stop(stop.reacts_to, _ROOM)
            await turn.bot._journal_dispatcher.drain_once()
            stopped = await turn.reply()
            assert stopped.stop_applied_receipt_order is not None
            assert (stopped.state, stopped.presentation) == (answered.state, answered.presentation)
        else:
            assert (await turn.reply()).state is rl.ReplyState.CANCELLED
    else:
        turn, waiting = await _start_requester_wait(tmp_path, monkeypatch, answer("Noted."))
        goals = turn.bot.journal_principal().goals
        await _send_goal(turn, 1, control)
    paused = await goals.get(_ROOM, _SOURCE)
    assert paused
    assert (paused.status, paused.reason) == (
        "paused",
        "user_paused" if control == "/goal pause" else "stopped_by_user",
    )
    await _send_goal(turn, 2, "Europe")
    assert await goals.get(_ROOM, _SOURCE) == paused
    assert "check deployment" not in goal_context(turn.models["default"].requests[-1].messages)
    await _send_goal(turn, 3, "/goal resume")
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed
    assert (completed.goal_id, completed.status) == (waiting.goal_id, "completed")
