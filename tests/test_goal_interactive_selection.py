"""Interactive selections that continue an agent's or a configured team's requester wait."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import reply_lifecycle as rl
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.turn_store import TurnStore
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.journal_helpers import admit_dispatch_event
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import (
    _ECHO_TOOL,
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _EchoTools,
    _new_bot,
    _require_echo_approval,
    _turn,
    echo_tool,  # noqa: F401 - pytest fixture
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.goals import Goal, GoalStore
    from mindroom.reply_turn.request import ResponseRequest
    from tests.fakes.scripted_model import ScriptStep
    from tests.test_reply_endings_characterization import _Turn


async def _start_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team: bool,
    continuation: list[list[ScriptStep]],
    member_scripts: dict[str, list[list[ScriptStep]]] | None = None,
) -> tuple[_Turn, Goal]:
    question = '```interactive\n{"question":"Which region?","options":[{"emoji":"✅","label":"Europe"}]}\n```'
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        team=team,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                answer(question),
                *continuation,
            ],
            **(member_scripts or {}),
        },
    )
    _serve_sent_question(turn)
    assert turn.bot.client is not None
    owner = turn.bot.matrix_id.full_id
    room = turn.bot.client.rooms[_ROOM]
    for user in (_REQUESTER, owner, "@mindroom_writer:localhost", "@mindroom_checker:localhost"):
        room.add_member(user, user, None)
    await _dispatch_room_message(
        turn,
        _SOURCE,
        2,
        {"msgtype": "m.text", "body": "/goal check deployment", "m.mentions": {"user_ids": [owner]}},
    )
    await drain_coalescing(turn.bot)
    waiting = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert waiting is not None
    assert waiting.waiting_for_requester
    return turn, waiting


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "reaction", "other_user", "restarting"),
    [
        pytest.param(False, False, False, False, id="typed"),
        pytest.param(False, True, False, False, id="reaction"),
        pytest.param(False, True, True, False, id="other-user"),
        pytest.param(False, False, False, True, id="typed-replay"),
        pytest.param(False, True, False, True, id="reaction-replay"),
        pytest.param(True, False, False, False, id="team-typed"),
        pytest.param(True, True, False, False, id="team-reaction"),
        pytest.param(True, False, False, True, id="team-typed-replay"),
        pytest.param(True, True, False, True, id="team-reaction-replay"),
    ],
)
async def test_selection_answers_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team: bool,
    reaction: bool,
    other_user: bool,
    restarting: bool,
) -> None:
    """A selected option is an answer from its actual author, even after acknowledgement recovery."""
    continuation = (
        [answer("Noted.")]
        if other_user
        else [calls(tool_call("complete_goal", "done", status="achieved")), answer("Checked Europe.")]
    )
    turn, waiting = await _start_question(tmp_path, monkeypatch, team=team, continuation=continuation)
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
            await turn.runner.inbox.finish_process_shutdown(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
            assert await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE) == waiting

    bot = turn.bot
    if restarting:
        bot = _new_bot(
            tmp_path,
            agent_name=waiting.owner_entity,
            team=team,
            direct_response_admission=False,
        )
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
    assert await principal.approvals.approval_continuation_for_source("$selection") is None
    assert ("Noted." if other_user else "Checked Europe.") in turn.homeserver.bodies[-1]
    selection_request = turn.models["default"].requests[2]
    assert "selected_option" in " ".join(message.get_content_string() for message in selection_request.messages)
    assert ("check deployment" in goal_context(selection_request.messages)) is not other_user


@pytest.mark.asyncio
async def test_team_selection_setup_failure_shows_its_detail_without_logging_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured team's failed selection still settles the acknowledgement with its error."""
    turn, _ = await _start_question(tmp_path, monkeypatch, team=True, continuation=[])
    question_id = (await turn.reply()).event_id
    assert question_id is not None
    detail = "Could not prepare the selection: Europe"

    def fail_metadata(_store: TurnStore, _record: object) -> None:
        raise RuntimeError(detail)

    monkeypatch.setattr(TurnStore, "build_run_metadata", fail_metadata)
    with capture_logs() as logs:
        await _dispatch_selection(turn, question_id, reaction=True, other_user=False)
        await drain_coalescing(turn.bot)

    assert detail in turn.homeserver.bodies[-1]
    [error] = [event for event in logs if event["event"] == "agent_error"]
    assert error["error_type"] == "RuntimeError"
    assert error["error_shape"]["chars"] == len(detail)
    assert detail not in repr(logs)


@pytest.mark.asyncio
@pytest.mark.usefixtures("echo_tool")
async def test_team_selection_continues_goal_but_does_not_approve_a_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real selection resumes the team leader, but its member must still ask before running a gated tool."""
    turn, waiting = await _start_question(
        tmp_path,
        monkeypatch,
        team=True,
        continuation=[calls(tool_call("delegate_task_to_members", "delegate", task="Check Europe"))],
        member_scripts={
            "writer-model": [calls(tool_call("echo", "approve", text="Europe"))],
            "checker-model": [answer("Checked Europe.")],
        },
    )
    question_id = (await turn.reply()).event_id
    assert question_id is not None
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    _require_echo_approval(turn)
    try:
        await _dispatch_selection(turn, question_id, reaction=True, other_user=False)
        await drain_coalescing(turn.bot)
    finally:
        await shutdown_approval_runtime()

    principal = turn.bot.journal_principal()
    active = await principal.goals.get(_ROOM, _SOURCE)
    assert active is not None
    assert (active.goal_id, active.status, active.auto_wake_count) == (
        waiting.goal_id,
        "active",
        waiting.auto_wake_count,
    )
    assert active.bound_reply_id != waiting.bound_reply_id
    pending = await principal.approvals.approval_continuation_for_source("$selection")
    assert pending is not None
    assert (pending.state, pending.entity_kind) == ("waiting", "team")
    [call] = pending.calls
    assert (call.tool_name, call.decision) == ("echo", None)
    assert not _EchoTools.calls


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
