"""Goal commands through command classification and the Matrix turn dispatcher."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.command_registry import BUILTIN_COMMAND_REGISTRY, command_has_side_effects
from mindroom.commands import goal_commands
from mindroom.commands.parsing import CommandType, is_goal_cancellation
from mindroom.config.agent import RoomConfig
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.history.summary_message import is_compaction_summary
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import TextDelta, TurnCompleted
from mindroom.turn_record import SourceDisposition
from mindroom.turns.facts import IngressFacts, command_for, source_disposition_for
from tests.authorization_helpers import make_test_command_handler_context
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.fakes.summary_model import summary_model
from tests.goal_helpers import goal_context
from tests.response_runner_helpers import _target
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import _REQUESTER, _ROOM, _SOURCE, _dispatch_room_message, _turn

if TYPE_CHECKING:
    from pathlib import Path

    from tests.test_reply_endings_characterization import _Turn

_HUMAN = IngressFacts(_REQUESTER, MESSAGE_SOURCE_KIND, _REQUESTER, physical_sender_is_human=True)


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("/goal", "status"),
        ("!goal PAUSE", "pause"),
        ("/goal clear", "clear"),
        ("/goal edit  Hello\nworld", "edit"),
    ],
)
def test_goal_command_authority(text: str, action: str) -> None:
    """Only a human-authored exact command gets the zero-model path."""
    command = command_for(_HUMAN, text)
    assert command
    assert command.type is CommandType.GOAL
    assert command.args["action"] == action
    if action == "edit":
        assert command.args["objective"] == "Hello\nworld"
    assert command_has_side_effects(command, BUILTIN_COMMAND_REGISTRY) == (action != "status")
    assert command_for(replace(_HUMAN, sender_entity_name="general"), text) is None
    assert command_for(replace(_HUMAN, acting_requester_id="@other:test"), text) is None
    assert command_for(_HUMAN, text, 2) is None


@pytest.mark.parametrize(
    "objective",
    ["pause the staging deploy", "clear the queue", "resume tomorrow", "edit", "editors wanted"],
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


def test_cancellation_only_strips_explicit_leading_mentions() -> None:
    """A name inside a normal sentence or a typed address is not a cancellation."""
    names = ("General", "Research Expert")
    assert is_goal_cancellation("@General @Research Expert Stop!", names)
    assert not is_goal_cancellation("@General stop the deployment", names)
    assert not is_goal_cancellation("Please @General stop", names)
    assert not is_goal_cancellation("@other stop", names)


async def _send(turn: _Turn, number: int, body: str) -> None:
    if number == 0:
        assert turn.bot.client is not None
        room = turn.bot.client.rooms[_ROOM]
        room.add_member(_REQUESTER, "Human", None)
        room.add_member("@mindroom_general:localhost", "General", None)
    content: dict[str, object] = {"msgtype": "m.text", "body": body}
    if body.startswith("@"):
        content["m.mentions"] = {"user_ids": ["@mindroom_general:localhost"]}
    if number:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": _SOURCE, "m.in_reply_to": {"event_id": _SOURCE}}
    await _dispatch_room_message(turn, f"$msg{number}" if number else _SOURCE, number + 2, content)
    await drain_coalescing(turn.bot)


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
    await _send(turn, 0, "/stop")
    assert turn.homeserver.bodies[-1] == "A path."


@pytest.mark.asyncio
async def test_goal_lifecycle_from_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parked thread costs nothing on status, conflict, edits, pause and clear; resume targets its owner."""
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
    await _send(turn, 0, "/goal check deployment")
    initial = await goals.get(_ROOM, _SOURCE)
    assert initial
    assert initial.status == "waiting"
    await _send(turn, 1, "/goal")
    assert "waiting for deploy" in turn.homeserver.bodies[-1]
    await _send(turn, 2, "/goal another task")
    assert await goals.get(_ROOM, _SOURCE) == initial
    await _send(turn, 3, "/goal pause")
    await _send(turn, 4, "!goal edit check staging")
    edited = await goals.get(_ROOM, _SOURCE)
    assert edited
    assert edited.objective == "check staging"
    assert edited.status == "paused"
    assert edited.revision == initial.revision + 2
    assert len(model.requests) == 2
    await _send(turn, 5, "/goal resume")
    completed = await goals.get(_ROOM, _SOURCE)
    assert completed
    assert completed.goal_id == initial.goal_id
    assert (completed.status, completed.outcome) == ("completed", "partial")
    assert "check staging" in goal_context(model.requests[2].messages)
    assert "check deployment" not in goal_context(model.requests[2].messages)
    await _send(turn, 6, "/goal clear")
    assert await goals.get(_ROOM, _SOURCE) is None
    assert len(model.requests) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "stop",
        "🎤 stop",
        "cancel goal",
        "stop the goal",
        "never mind",
        "@general stop",
        "@mindroom_general:localhost cancel goal",
        "@General stop the goal",
        "@general never mind",
    ],
)
async def test_requester_can_cancel_a_parked_goal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """No automated continuation, fresh proposal or carry-on prompt follows a standalone cancellation."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "wait", reason="external dependency")),
                answer("Waiting."),
            ],
        },
    )
    await _send(turn, 0, "/goal watch deployment")
    if text.startswith("@"):
        turn.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
    await _send(turn, 1, text)
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal
    assert goal.status == "paused"
    assert goal.reason == "user_cancelled"
    assert len(turn.models["default"].requests) == 2


@pytest.mark.asyncio
async def test_wait_wakes_on_requester_then_pause_requires_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check-in does not replace the objective; ordinary tasks while paused inherit no tools."""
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
                answer("Unrelated answer."),
            ],
        },
    )
    await _send(turn, 0, "/goal watch deployment")
    await _send(turn, 1, "Let's change focus")
    goals = turn.bot.journal_principal().goals
    goal = await goals.get(_ROOM, _SOURCE)
    assert goal
    assert goal.status == "paused"
    assert goal.reason == "task switched"
    assert goal.objective == "watch deployment"
    await _send(turn, 2, "How are you?")
    assert goal == await goals.get(_ROOM, _SOURCE)
    first, _, wake, _, unrelated = turn.models["default"].requests
    assert "watch deployment" in goal_context(wake.messages)
    assert "watch deployment" not in goal_context(unrelated.messages)
    assert not any(tool.name.endswith("_goal") for tool in unrelated.tools)
    assert system_text(first.messages) == system_text(wake.messages) == system_text(unrelated.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("output_limit", [False, True])
async def test_last_request_pauses_the_edited_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    output_limit: bool,
) -> None:
    """A concurrent edit changes the objective, not the running turn's exhausted budget."""

    async def edit() -> None:
        goal = await goals.get(_ROOM, _SOURCE)
        assert goal
        assert await goals.change(goal, "edit", "new objective")

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                [
                    Await(edit),
                    TextDelta("Checking."),
                    TurnCompleted(
                        message=Message(role="assistant", content="Checking."),
                        stop_reason="output_limit" if output_limit else "end",
                    ),
                ],
            ],
        },
    )
    turn.bot.config.agents["general"].max_model_calls_per_turn = 3 if output_limit else 1
    goals = turn.bot.journal_principal().goals
    await _send(turn, 0, "/goal old objective")
    goal = await goals.get(_ROOM, _SOURCE)
    assert goal
    assert len(turn.models["default"].requests) == 1
    assert (goal.objective, goal.status, goal.reason) == ("new objective", "paused", "budget_limit")


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_during_fold", [False, True])
async def test_edit_notifies_once_and_invalidates_stale_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pause_during_fold: bool,
) -> None:
    """A fold keeps the edited objective, but cannot restart a goal paused during summarization."""

    async def edit() -> None:
        goals = turn.bot.journal_principal().goals
        goal = await goals.get(_ROOM, _SOURCE)
        assert goal
        assert await goals.change(goal, "edit", "new objective")

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["compact_context"],
        scripts={
            "default": [
                [Await(edit), *calls(tool_call("complete_goal", "stale", status="achieved"))],
                answer("Rechecking."),
                calls(tool_call("compact_context", "fold")),
                calls(tool_call("complete_goal", "current", status="partial")),
                answer("Updated."),
            ],
        },
    )

    async def summarize(**_kwargs: object) -> str:
        if pause_during_fold:
            goals = turn.bot.journal_principal().goals
            goal = await goals.get(_ROOM, _SOURCE)
            assert goal
            assert await goals.change(goal, "pause", "user_command")
        return "Deployment check in progress."

    summary = AsyncMock(side_effect=summarize)
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summary)
    turn.bot.config.models["default"].context_window = 100_000
    turn.bot.config.models["summary"] = turn.bot.config.models["default"].model_copy(update={"id": "summary-model"})
    assert turn.bot.config.defaults.compaction
    turn.bot.config.defaults.compaction.model = "summary"
    turn.models["summary"] = summary_model()
    await _send(turn, 0, "/goal old objective")
    requests = turn.models["default"].requests
    assert any("Goal changed" in m.get_content_string() for m in requests[1].messages)
    assert "Goal edited" in goal_context(requests[1].messages)
    assert "new objective" in goal_context(requests[1].messages)
    summary.assert_awaited_once()
    if pause_during_fold:
        assert len(requests) == 3
        paused = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
        assert paused
        assert paused.status == "paused"
        return
    assert any(is_compaction_summary(m) for m in requests[3].messages)
    context = goal_context(requests[3].messages)
    assert "Goal edited" not in context
    assert "old objective" not in context
    assert context.count("new objective") == 1
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal
    assert goal.outcome == "partial"
    assert goal.objective == "new objective"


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
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=AsyncMock(),
    )
    for action in ("edit forbidden", "pause", "clear"):
        command = command_for(_HUMAN, f"/goal {action}")
        assert command
        await goal_commands.handle_goal_command(context, command, other, other)
        saved = await store.get(_ROOM, _SOURCE)
        if action.startswith("edit") or admin == "neither":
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
    await _send(turn, 0, "/goal watch")
    monkeypatch.setattr(turn.runner, "_prepare_agent_turn", AsyncMock(side_effect=RuntimeError("setup failed")))
    await _send(turn, 1, "/goal resume")
    saved = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert saved
    assert (saved.status, saved.reason) == ("paused", "turn_error")
