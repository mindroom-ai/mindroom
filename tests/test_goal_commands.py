"""Goal commands through command classification and the Matrix turn dispatcher."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.command_registry import BUILTIN_COMMAND_REGISTRY, command_has_side_effects
from mindroom.commands import goal_commands
from mindroom.commands.parsing import CommandType
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.llm.messages import system_text
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE
from mindroom.turn_record import SourceDisposition
from mindroom.turns.facts import IngressFacts, command_for, source_disposition_for
from tests import test_event_journal_store as journal_tests
from tests.authorization_helpers import make_test_command_handler_context
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _target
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
    _stop,
    _turn,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.goals import Goal
    from tests.fakes.scripted_model import ScriptStep
    from tests.test_reply_endings_characterization import _Turn


_HUMAN = IngressFacts(_REQUESTER, MESSAGE_SOURCE_KIND, _REQUESTER, physical_sender_is_human=True)


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("/goal", "status"),
        ("!goal PAUSE", "pause"),
        ("/goal clear", "clear"),
    ],
)
def test_goal_command_authority(text: str, action: str) -> None:
    """Only a human-authored exact command gets the zero-model path."""
    command = command_for(_HUMAN, text)
    assert command
    assert command.type is CommandType.GOAL
    assert command.args["action"] == action
    assert command_has_side_effects(command, BUILTIN_COMMAND_REGISTRY) == (action != "status")
    assert command_for(replace(_HUMAN, sender_entity_name="general"), text) is None
    assert command_for(replace(_HUMAN, acting_requester_id="@other:test"), text) is None
    assert command_for(_HUMAN, text, 2) is None


@pytest.mark.parametrize(
    "objective",
    ["fix the CI", "pause-button styling", "editors wanted"],
)
def test_natural_objectives_are_not_controls(objective: str) -> None:
    """Subcommand prefixes do not grant control authority."""
    for prefix in ("/goal", "!goal"):
        text = f"{prefix} {objective}"
        assert command_for(_HUMAN, text) is None
        assert source_disposition_for(_HUMAN, text) is SourceDisposition.GOAL


def test_exact_resume_is_a_control() -> None:
    """Only the exact keyword resumes a goal."""
    for prefix in ("/goal", "!goal"):
        assert source_disposition_for(_HUMAN, f"{prefix} resume") is SourceDisposition.GOAL_RESUME


@pytest.mark.asyncio
async def test_slash_stop_without_plugin_is_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The unregistered path is not a built-in goal command."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("A path.")]},
    )
    await _send_goal(turn, 0, "/stop")
    assert turn.homeserver.bodies[-1] == "A path."


@pytest.mark.asyncio
async def test_goal_status_requires_the_responders_own_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sharing a room with the goal owner does not mean the command bot decrypted its source."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": []})
    steward = turn.bot.journal_principal()
    goal = await steward.goals.start(
        _ROOM,
        _SOURCE,
        owner_entity="writer",
        owner_entity_kind="team",
        requester_id=_REQUESTER,
        invocation="$private",
        objective="secret objective",
        reply_id="prior",
    )
    assert goal
    later = await steward.goals.change(goal, "bind", reply_id="later")
    assert later
    assert await steward.goals.change(later, "wait", "secret reason")
    await _send_goal(turn, 0, "/goal")
    hidden = turn.homeserver.bodies[-1]
    assert "secret" not in hidden
    assert "waiting" in hidden
    assert "Owner: writer" in hidden
    assert "Objective hidden" in hidden
    await journal_tests.admit(steward, "$private", room_id=_ROOM, thread_id=_SOURCE)
    await _send_goal(turn, 1, "/goal")
    visible = turn.homeserver.bodies[-1]
    assert "secret objective" in visible
    assert "secret reason" not in visible
    await journal_tests.admit(
        turn.bot.orchestrator.event_journal_store().principal("writer@other"),
        "$delete",
        kind=EventKind.REDACTION,
        room_id=_ROOM,
        redacts="$private",
        content={},
    )
    await _send_goal(turn, 2, "/goal")
    assert "No goal here" in turn.homeserver.bodies[-1]


@pytest.mark.asyncio
async def test_goal_lifecycle_from_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parked thread costs nothing on status, conflict, pause and clear; resume targets its owner."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "wait", reason="waiting for deploy")),
                answer("Standing by."),
                calls(tool_call("complete_goal", "done", status="partial", summary="deployed")),
                answer("Finished."),
            ],
        },
    )
    model = turn.models["default"]
    goals = turn.bot.journal_principal().goals
    await _send_goal(turn, 0, "/goal check deployment")
    initial = await goals.get(_ROOM, _SOURCE)
    assert initial
    assert initial.status == "waiting"
    await _send_goal(turn, 1, "/goal")
    assert "waiting for deploy" in turn.homeserver.bodies[-1]
    await _send_goal(turn, 2, "/goal another task")
    assert await goals.get(_ROOM, _SOURCE) == initial
    await _send_goal(turn, 3, "/goal pause")
    paused = await goals.get(_ROOM, _SOURCE)
    assert paused
    assert paused.reason == "user_paused"
    assert paused.status == "paused"
    assert paused.revision == initial.revision + 1
    assert len(model.requests) == 2
    await _send_goal(turn, 5, "/goal resume")
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed
    assert completed.goal_id == initial.goal_id
    assert (completed.status, completed.outcome) == ("completed", "partial")
    assert "check deployment" in goal_context(model.requests[2].messages)
    await _send_goal(turn, 6, "/goal clear")
    assert await goals.get(_ROOM, _SOURCE) is None
    assert len(model.requests) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["pause extra", "resume extra", "clear extra", "edit task", "done", "DONE task"])
async def test_invalid_goal_control_never_starts_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
) -> None:
    """Reserved words are not task prefixes, even in an empty conversation."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": []})
    await _send_goal(turn, 0, f"/goal {text}")
    assert "Usage: /goal" in turn.homeserver.bodies[-1]
    assert not turn.models["default"].requests
    assert not await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["pause", "clear"])
async def test_goal_control_stops_bound_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    """The control cancels a blocked model request without waiting for another tool boundary."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [[_blocks(running)]]},
    )
    async with asyncio.timeout(8), asyncio.TaskGroup() as tasks:
        tasks.create_task(_send_goal(turn, 0, "/goal check deployment"))
        await running.wait()
        await _send_goal(turn, 1, f"/goal {action}")
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    if action == "clear":
        assert goal is None
    else:
        assert goal
        assert (goal.status, goal.reason) == ("paused", "user_paused")
    assert (await turn.reply()).stop_receipt_order is not None


@pytest.mark.asyncio
async def test_prose_only_goal_pauses_at_tool_request_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even without a tool call, the goal cannot continue past the last allowed request."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("Still working.") for _ in range(3)]},
    )
    turn.bot.config.agents["general"].max_tool_calls_per_turn = 1
    await _send_goal(turn, 0, "/goal investigate")
    assert len(turn.models["default"].requests) == 3
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal
    assert (goal.status, goal.reason) == ("paused", "step_limit")


@pytest.mark.asyncio
async def test_wait_wakes_on_requester_then_pause_requires_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check-in keeps the objective; unrelated turns while paused can only get a refusal from start_goal."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "wait", reason="check-in")),
                answer("Waiting."),
                calls(tool_call("pause_goal", "pause", reason="task switched")),
                answer("Paused."),
                calls(tool_call("start_goal", "start", goal="Replace the paused goal")),
                answer("Unrelated answer."),
            ],
        },
    )
    await _send_goal(turn, 0, "/goal watch deployment")
    await _send_goal(turn, 1, "Let's change focus")
    goals = turn.bot.journal_principal().goals
    goal = await goals.get(_ROOM, _SOURCE)
    assert goal
    assert goal.status == "paused"
    assert goal.reason == "task switched"
    assert goal.objective == "watch deployment"
    await _send_goal(turn, 2, "How are you?")
    assert goal == await goals.get(_ROOM, _SOURCE)
    first, _, wake, _, unrelated, after_refusal = turn.models["default"].requests
    assert "watch deployment" in goal_context(wake.messages)
    assert "watch deployment" not in goal_context(unrelated.messages)
    assert [tool.name for tool in unrelated.tools if tool.name.endswith("_goal")] == ["start_goal"]
    assert any(
        message.role == "tool" and "This turn cannot start a goal." in message.get_content_string()
        for message in after_refusal.messages
    )
    assert system_text(first.messages) == system_text(wake.messages) == system_text(unrelated.messages)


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
    assert (waiting.status, waiting.reason) == ("waiting", None)
    return turn, waiting


@pytest.mark.asyncio
async def test_goal_waits_for_requesters_next_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A native wait delivers the question, then ordinary Matrix ingress continues the same goal."""
    turn, waiting = await _start_requester_wait(tmp_path, monkeypatch)
    goals = turn.bot.journal_principal().goals
    assert "Which region should I check?" in turn.homeserver.bodies[-1]
    await _send_goal(turn, 1, "/goal")
    assert "waiting for requester reply" in turn.homeserver.bodies[-1]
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
@pytest.mark.parametrize("team", [False, True])
async def test_requester_wait_on_last_model_call_pauses_for_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team: bool,
) -> None:
    """A tool-only reply at the request cap cannot park the goal waiting for an undelivered question."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True))]},
        team=team,
    )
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
    assert len(turn.models["default"].requests) == 1
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal is not None
    assert (goal.status, goal.reason) == ("paused", "budget_limit")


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


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", ["room", "platform", "neither"])
async def test_goal_command_permissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, admin: str) -> None:
    """A second user's room power can halt work, but cannot change the task or resume it."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": []})
    store = turn.bot.journal_principal().goals
    initial = await store.start(
        _ROOM,
        _SOURCE,
        owner_entity="general",
        owner_entity_kind="agent",
        requester_id=_REQUESTER,
        invocation="start",
        objective="first",
        reply_id="prior",
    )
    assert initial
    other = "@other:localhost"
    monkeypatch.setattr(
        goal_commands,
        "room_admin_power_user",
        AsyncMock(return_value=other if admin == "room" else None),
    )
    monkeypatch.setattr(goal_commands, "is_platform_administrator", lambda *_: admin == "platform")
    context = make_test_command_handler_context(
        client=turn.bot.client,
        config=turn.bot.config,
        runtime_paths=turn.bot.runtime_paths,
        logger=turn.bot.logger,
        stable_target=_target(thread_id=_SOURCE),
        goals=store,
        receipt_order=1,
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(),
    )
    for action in ("pause", "clear"):
        command = command_for(_HUMAN, f"/goal {action}")
        assert command
        await goal_commands.handle_goal_command(context, command, other, other)
        saved = await store.get(_ROOM, _SOURCE)
        if admin == "neither":
            assert saved == initial
        elif action == "pause":
            assert saved
            assert saved.status == "paused"
        else:
            assert saved is None


@pytest.mark.asyncio
async def test_failed_resume_preparation_pauses_goal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failure after binding, before generation, is still a terminal goal error."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [calls(tool_call("wait_goal", "wait", reason="pending")), answer("Waiting.")]},
    )
    await _send_goal(turn, 0, "/goal watch")
    monkeypatch.setattr(turn.runner, "_prepare_agent_turn", AsyncMock(side_effect=RuntimeError("setup failed")))
    await _send_goal(turn, 1, "/goal resume")
    saved = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert saved
    assert (saved.status, saved.reason) == ("paused", "turn_error")
