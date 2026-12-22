"""A workflow run's questions to its requester: the card, the answers that count, and `!answer` (engine harness)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, patch

import nio
import pytest
import pytest_asyncio
from aiohttp import ClientError

from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.matrix.event_types import (
    WORKFLOW_ANSWER_EVENT_TYPE,
    WORKFLOW_ANSWER_REJECTED_EVENT_TYPE,
    WORKFLOW_QUESTION_CONTENT_KEY,
    WORKFLOW_RUN_CONTENT_KEY,
)
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED, PROCESS_EXIT_OBSERVED
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workflow_runs import interactions
from mindroom.workflow_runs.answers import (
    answer_command,
    answer_question,
    handle_workflow_answer,
    notice,
    question_id,
    send_notice,
)
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRun, WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunStoreError
from tests.workflow_helpers import StackRoom, WorkflowStack, assert_workflow_store_off_loop, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase

_ROOM = "!room:example.test"
_THREAD = "$thread:example.test"
_ALICE = "@alice:example.test"
_DEPLOY = {"question": "Deploy?\nIt is Friday.", "options": ["Yes", "No"]}
_WHEN = {"question": "When shall it run?", "options": None}


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """The harness with a room, and one started run that lets one call work at a time."""
    with workflow_stack(tmp_path, require_approval=()) as stack:
        stack.show()
        await stack.start(max_concurrent=1)
        yield stack
        await stack.engine.close()


def _room(stack: WorkflowStack) -> StackRoom:
    assert stack.room is not None
    return stack.room


def _cards(stack: WorkflowStack) -> list[dict[str, Any]]:
    """Return each question card as every post or edit of one said it, in order."""
    return _room(stack).carried(WORKFLOW_QUESTION_CONTENT_KEY)


def _posts(stack: WorkflowStack) -> list[tuple[str, dict[str, Any]]]:
    """Return the event ID and the content of each question card as it was posted, without its edits."""
    posts = [(event_id, content) for event_id, _, content in _room(stack).events if "m.new_content" not in content]
    return [(event_id, content) for event_id, content in posts if WORKFLOW_QUESTION_CONTENT_KEY in content]


async def _ask(stack: WorkflowStack, key: str = "@0", request: dict[str, Any] = _DEPLOY) -> dict[str, Any]:
    """Make an `ask_user` call of the stack's run and return what answers its card: the IDs a client sends."""
    receipt = await stack.submit(key, "ask", request)
    assert receipt.state == "waiting"
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    place = {"run_id": stack.run_id, "node_id": receipt.id, "sender": _ALICE, "room_id": _ROOM, "thread_id": _THREAD}
    return {**place, "card_event_id": node.links["event_id"]}


async def _answer(stack: WorkflowStack, card: dict[str, Any], **answer: object) -> str:
    answer = {"option": None, "text": None, **answer}
    return await answer_question(stack.engine, **{**card, **answer})  # type: ignore[arg-type]


def _node_state(stack: WorkflowStack, key: str = "@0") -> tuple[WorkflowNodeState, object]:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node.state, node.waiting_on


@pytest.mark.asyncio
async def test_ask_waits_then_returns_the_chosen_option(stack: WorkflowStack) -> None:
    """The question is one card in the run's thread; the requester's answer completes the call with the option."""
    card = await _ask(stack)
    run = stack.store.get_run(stack.run_id)
    qid = question_id(stack.run_id, 1, 1)
    (event_id, content), asked = _posts(stack)[0], _cards(stack)[0]

    assert asked == {
        "run": stack.run_id,
        "node": "n1",
        "question_id": qid,
        "requester": _ALICE,
        "text": "Deploy?\nIt is Friday.",
        "options": ["Yes", "No"],
        "free_text": False,
        "status": "open",
        "answer": None,
    }
    assert (qid[0], len(qid), event_id) == ("q", 7, card["card_event_id"])
    assert content["body"] == (
        f"Question {qid}: Deploy?\nIt is Friday. 1. Yes 2. No. Answer with !answer {qid} <number or text>."
    )
    assert (content["msgtype"], content["m.relates_to"]["event_id"]) == ("m.notice", _THREAD)
    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")
    assert run.state is WorkflowRunState.WAITING

    assert await _answer(stack, card, option="Yes") == "accepted"

    assert _cards(stack)[-1] == {**asked, "status": "answered", "answer": "Yes"}
    assert (
        _room(stack).events[-1][2]["m.new_content"]["body"] == f"Question {qid}: Deploy?\nIt is Friday. Answered: Yes."
    )
    assert await stack.result("@0", "ask", _DEPLOY) == "Yes"
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_free_text_question_takes_any_text_and_no_option(stack: WorkflowStack) -> None:
    """A question without options is answered in the requester's words."""
    card = await _ask(stack, request=_WHEN)
    qid = question_id(stack.run_id, 1, 1)

    assert (_cards(stack)[0]["options"], _cards(stack)[0]["free_text"]) == ([], True)
    assert _posts(stack)[0][1]["body"] == f"Question {qid}: When shall it run? Answer with !answer {qid} <text>."
    assert await _answer(stack, card, option="Yes") == "not_an_option"
    assert await _answer(stack, card, text="  ") == "not_an_option"
    assert await _answer(stack, card, text="after lunch") == "accepted"
    assert await stack.result("@0", "ask", _WHEN) == "after lunch"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before-recovery", "starting", "dropped-lane"])
async def test_restart_does_not_post_a_question_without_a_caller(stack: WorkflowStack, stage: str) -> None:
    """The same script now selects only B, but the saved question in lane A has not become stale yet."""
    source, every_time = tool_args("counter", "answer"), {"cached": False}
    stack.counting_tool.answers = [["A", "B"], ["B"]]
    assert await stack.result("@0", "tool", source, every_time) == ["A", "B"]
    key = "/1:A@0"
    await stack.submit("@1", "group", {"op": "parallel"}, {"members": ["/1:A", "/1:B"]})
    _room(stack).refuse_sends = True
    with pytest.raises(Exception, match="could not be posted"):
        await stack.submit(key, "ask", _DEPLOY)
    _room(stack).refuse_sends = False
    await stack.restart()
    room = _room(stack)
    room.client.room_messages = AsyncMock(return_value=nio.RoomMessagesResponse(room.room_id, [], "start", None))
    release = asyncio.Event()
    lane_b = None
    try:
        if stage == "starting":
            run = stack.store.get_run(stack.run_id)
            assert (await stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING
        if stage == "dropped-lane":
            assert await stack.recover() == [stack.run_id]
            assert await stack.result("@0", "tool", source, every_time) == ["B"]
            await stack.submit("@1", "group", {"op": "parallel"}, {"members": ["/1:B"]})
            stack.counting_tool.after_effect = release.wait
            lane_b = await stack.submit("/1:B@0", "tool", tool_args("counter", "append", line="B"))
            await stack.until(lambda: stack.counting_tool.lines == ["B"])
        saved = stack.store.get_node(stack.run_id, key)
        assert saved is not None
        assert (saved.stale, saved.state) == (False, WorkflowNodeState.WAITING)

        await stack.views.show(stack.run_id)
        await stack.views.show(stack.run_id)

        room.client.room_messages.assert_awaited_once()
        assert _posts(stack) == []
        assert await answer_command(stack.engine, room_id=_ROOM, thread_id=_THREAD, sender=_ALICE, text="Yes") == (
            "No open question for you in this thread."
        )
        if lane_b is not None:
            release.set()
            assert (await stack.settled(lane_b)).result == "appended"
            await stack.finish_attempt("done")
            dropped = stack.store.get_node(stack.run_id, key)
            assert dropped is not None
            assert (dropped.stale, dropped.state) == (True, WorkflowNodeState.CANCELLED)
            assert _cards(stack) == []
    finally:
        release.set()


def _visible_card_page(stack: WorkflowStack, **source_updates: object) -> nio.RoomMessagesResponse:
    """Serve the original question as a real nio event decoded from room history."""
    event_id, content = _posts(stack)[0]
    room = _room(stack)
    event = nio.Event.parse_event(
        {
            "event_id": event_id,
            "room_id": room.room_id,
            "sender": room.client.user_id,
            "origin_server_ts": 1000,
            "type": "m.room.message",
            "content": content,
            **source_updates,
        },
    )
    assert isinstance(event, nio.Event)
    return nio.RoomMessagesResponse(room.room_id, [event], "start", None)


async def _restart_after_question_ack_loss(stack: WorkflowStack) -> dict[str, Any]:
    card = await _ask(stack, request=_WHEN)
    run = stack.store.get_run(stack.run_id)
    stack.store.update_node(stack.run_id, "@0", 1, run.epoch, links={})
    await stack.restart()
    return card


@pytest.mark.asyncio
@pytest.mark.parametrize("replaying", [False, True], ids=["before-replay", "during-replay-encrypted"])
async def test_restart_adopts_a_visible_question_read_only(stack: WorkflowStack, *, replaying: bool) -> None:
    """A lost ACK can leave a visible card that must still take answers before the script reattaches."""
    if replaying:
        stack.show(encrypted=True)
    card = await _restart_after_question_ack_loss(stack)
    room = _room(stack)
    room.client.room_messages = AsyncMock(return_value=_visible_card_page(stack))
    if replaying:
        await stack.recover()
        await stack.submit("@1", "sleep", {"seconds": 3600})

    await stack.views.show(stack.run_id)

    sent = [call.kwargs["content"] for call in room.client.room_send.await_args_list]
    assert sum(WORKFLOW_QUESTION_CONTENT_KEY in content for content in sent) == 1
    assert await _answer(stack, card, text="after lunch") == "accepted"
    if not replaying:
        await stack.recover()
    assert (await stack.submit("@0", "ask", _WHEN)).result == "after lunch"
    assert len(_posts(stack)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [nio.ProtocolError, ClientError, TimeoutError])
async def test_incomplete_history_does_not_adopt_question(stack: WorkflowStack, error: type[Exception]) -> None:
    """A page with a matching card proves nothing if the next page could hide a duplicate."""
    card = await _restart_after_question_ack_loss(stack)
    room = _room(stack)
    page = _visible_card_page(stack)
    page.end = "next"
    room.client.room_messages = AsyncMock(side_effect=[page, error("page two")])

    await stack.views.show(stack.run_id)

    assert [call.kwargs["start"] for call in room.client.room_messages.await_args_list] == [None, "next"]
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert "event_id" not in node.links
    sent = [call.kwargs["content"] for call in room.client.room_send.await_args_list]
    assert sum(WORKFLOW_QUESTION_CONTENT_KEY in content for content in sent) == 1
    assert await _answer(stack, card, text="too soon") == "no_longer_open"

    await stack.recover()
    again = await _ask(stack, request=_WHEN)
    assert again["card_event_id"] == card["card_event_id"]
    assert len(_posts(stack)) == 1
    assert await _answer(stack, card, text="after lunch") == "accepted"
    assert await _answer(stack, card, text="later") == "already_answered"


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["plugin-reload", "process-exit"])
async def test_revoked_attempt_only_recovers_already_visible_questions(stack: WorkflowStack, revocation: str) -> None:
    """A durably revoked attempt cannot first post a question while process cleanup is pending."""
    card = await _ask(stack, request=_WHEN)
    run = stack.store.get_run(stack.run_id)
    stack.store.update_node(stack.run_id, "@0", 1, run.epoch, links={})
    room = _room(stack)
    room.refuse_sends = True
    with pytest.raises(ScriptRuntimeUnavailableError, match="could not be posted"):
        await stack.submit("@1", "ask", _DEPLOY)

    script_run_id = stack.attempt.run_id
    if revocation == "plugin-reload":
        pending = stack.script_store.request_cancel(script_run_id, reason=PLUGIN_TOOLS_CHANGED)
    else:
        pending = stack.script_store.record_process_exit(
            script_run_id,
            exit_code=0,
            error=None,
            output="",
            cancellation_reason=PROCESS_EXIT_OBSERVED,
        )
    assert pending.state is ScriptRunState.RUNNING
    assert not pending.accepts_calls
    room.refuse_sends = False
    room.client.room_messages = AsyncMock(return_value=_visible_card_page(stack))
    room.client.room_send.reset_mock()

    await stack.views.show(stack.run_id)

    assert [event_id for event_id, _ in _posts(stack)] == [card["card_event_id"]]
    sent = [call.kwargs["content"] for call in room.client.room_send.await_args_list]
    assert not any(WORKFLOW_QUESTION_CONTENT_KEY in content for content in sent)
    assert await _answer(stack, card, text="after lunch") == "accepted"


@pytest.mark.asyncio
async def test_question_retry_rechecks_revocation_after_each_send(stack: WorkflowStack) -> None:
    """A reload during one question's PUT stops the view from first-posting the next question."""
    room = _room(stack)
    room.refuse_sends = True
    for key, request in (("@0", _WHEN), ("@1", _DEPLOY)):
        with pytest.raises(ScriptRuntimeUnavailableError, match="could not be posted"):
            await stack.submit(key, "ask", request)
    room.refuse_sends = False
    room.client.room_messages = AsyncMock(return_value=nio.RoomMessagesResponse(room.room_id, [], "start", None))

    sending, release = asyncio.Event(), asyncio.Event()
    send = room.client.room_send

    async def blocked_send(*, content: dict[str, Any], **kwargs: object) -> nio.RoomSendResponse | nio.RoomSendError:
        if content.get(WORKFLOW_QUESTION_CONTENT_KEY, {}).get("node") == "n1":
            sending.set()
            await release.wait()
        return await send(content=content, **kwargs)

    room.client.room_send = AsyncMock(side_effect=blocked_send)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(stack.views.show(stack.run_id))
        await stack.until(sending.is_set)
        revoked = stack.script_store.request_cancel(stack.attempt.run_id, reason=PLUGIN_TOOLS_CHANGED)
        assert not revoked.accepts_calls
        release.set()

    assert [card["node"] for card in _cards(stack)] == ["n1"]
    room.client.room_messages.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["sender", "room", "thread", "edit", "generation", "duplicate", "unreadable", "revoked"],
)
async def test_restart_requires_positive_proof_of_the_original_question(stack: WorkflowStack, change: str) -> None:
    """No link is adopted from an unreadable, unauthorized, ambiguous or unrelated card."""
    card = await _restart_after_question_ack_loss(stack)
    _, content = _posts(stack)[0]
    stale_card = {**content[WORKFLOW_QUESTION_CONTENT_KEY], "question_id": "not-the-original-id"}
    changes = {
        "sender": {"sender": "@mallory:example.test"},
        "room": {"room_id": "!other:example.test"},
        "thread": {"content": {**content, "m.relates_to": {"rel_type": "m.thread", "event_id": "$other"}}},
        "edit": {"content": {**content, "m.new_content": content}},
        "generation": {"content": {**content, WORKFLOW_QUESTION_CONTENT_KEY: stale_card}},
    }
    page = _visible_card_page(stack, **changes.get(change, {}))
    if change == "duplicate":
        page.end = "next"
    second = _visible_card_page(stack, event_id="$another")

    async def read_history(
        *_args: object,
        start: str | None = None,
        **_kwargs: object,
    ) -> nio.RoomMessagesResponse | nio.RoomMessagesError:
        if change == "revoked":
            stack.access = "revoked"
        if change == "unreadable":
            return nio.RoomMessagesError("forbidden", "M_FORBIDDEN")
        return page if start is None else second

    _room(stack).client.room_messages = AsyncMock(side_effect=read_history)
    await stack.views.show(stack.run_id)
    stack.access = None

    assert await _answer(stack, card, text="after lunch") == "no_longer_open"
    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")


@pytest.mark.asyncio
async def test_slow_question_history_does_not_block_another_runs_card(stack: WorkflowStack) -> None:
    """The live view loop can show another run before the first run's Matrix history read returns."""
    await _restart_after_question_ack_loss(stack)
    reading = asyncio.Event()
    pending = asyncio.Future[nio.RoomMessagesResponse]()
    recovery = None

    async def read_history(*_args: object, **_kwargs: object) -> nio.RoomMessagesResponse:
        nonlocal recovery
        recovery = asyncio.current_task()
        reading.set()
        return await pending

    room = _room(stack)
    room.client.room_messages = AsyncMock(side_effect=read_history)
    await stack.views.start()
    try:
        await stack.until(reading.is_set)
        other = await stack.start(title="Another run")
        await stack.until(lambda: any(card["run"] == other.run_id for card in room.carried(WORKFLOW_RUN_CONTENT_KEY)))
        assert not pending.done()
    finally:
        await stack.views.close()
    assert pending.cancelled()
    assert recovery is not None
    assert recovery.cancelled()


@pytest.mark.asyncio
async def test_stop_can_cancel_a_question_while_its_history_lookup_is_pending(stack: WorkflowStack) -> None:
    """Stop doesn't wait for Matrix history, and a proven card is closed without adopting an answerable link."""
    card = await _restart_after_question_ack_loss(stack)
    reading, release = asyncio.Event(), asyncio.Event()

    async def read_history(*_args: object, **_kwargs: object) -> nio.RoomMessagesResponse:
        reading.set()
        await release.wait()
        return _visible_card_page(stack)

    _room(stack).client.room_messages = AsyncMock(side_effect=read_history)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(stack.views.show(stack.run_id))
        try:
            async with asyncio.timeout(1):
                await reading.wait()
                await stack.engine.cancel(stack.run_id, reason="Stopped.")
        finally:
            release.set()

    saved = stack.store.get_node(stack.run_id, "@0")
    assert saved is not None
    assert (saved.state, saved.links.get("event_id")) == (WorkflowNodeState.CANCELLED, None)
    assert await _answer(stack, card, text="after lunch") == "no_longer_open"
    assert len(_posts(stack)) == 1
    assert [question["status"] for question in _cards(stack)] == ["open", "cancelled"]
    assert _room(stack).events[-1][2]["m.relates_to"] == {"rel_type": "m.replace", "event_id": card["card_event_id"]}


@pytest.mark.asyncio
async def test_restart_between_posting_and_saving_posts_one_card(stack: WorkflowStack) -> None:
    """A primary that sent the card and stopped before it saved the event sends again and gets the same event."""
    card = await _ask(stack)
    run = stack.store.get_run(stack.run_id)
    stack.store.update_node(stack.run_id, "@0", 1, run.epoch, links={})
    stack = await stack.restart()
    await stack.recover()

    again = await _ask(stack)

    assert len(_posts(stack)) == 1
    assert again["card_event_id"] == card["card_event_id"]


@pytest.mark.asyncio
async def test_answer_during_a_restart_is_returned_without_asking_twice(stack: WorkflowStack) -> None:
    """An answer that comes while no attempt runs is saved on the call, and the next attempt reads it back."""
    card = await _ask(stack, request=_WHEN)
    stack = await stack.restart()

    assert await _answer(stack, card, text="after lunch") == "accepted"
    await stack.recover()
    receipt = await stack.submit("@0", "ask", _WHEN)

    assert (receipt.state, receipt.cached, receipt.result) == ("completed", True, "after lunch")
    assert len(_posts(stack)) == 1


@pytest.mark.parametrize(
    ("change", "outcome"),
    [
        ({"sender": "@mallory:example.test"}, "not_for_you"),
        ({"room_id": "!other:example.test"}, "wrong_place"),
        ({"thread_id": "$other:example.test"}, "wrong_place"),
        ({"card_event_id": "$card-of-generation-1"}, "no_longer_open"),
        ({"option": "Maybe"}, "not_an_option"),
        ({"option": None, "text": "Yes, but later"}, "not_an_option"),
    ],
)
@pytest.mark.asyncio
async def test_rejected_answers_change_nothing_and_say_why(
    stack: WorkflowStack,
    change: dict[str, Any],
    outcome: str,
) -> None:
    """An answer counts only from the requester, in the run's room and thread, to the open card, with an option."""
    card = await _ask(stack)

    assert await _answer(stack, {**card, **change}, **{"option": "Yes", **change}) == outcome

    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")
    assert _cards(stack)[-1]["status"] == "open"


def _answer_event(card: dict[str, Any], content: dict[str, object], sender: str = _ALICE) -> nio.UnknownEvent:
    relation = {"rel_type": "m.thread", "event_id": _THREAD, "m.in_reply_to": {"event_id": card["card_event_id"]}}
    source = {
        "type": WORKFLOW_ANSWER_EVENT_TYPE,
        "sender": sender,
        "event_id": "$answer",
        "origin_server_ts": 1,
        "content": {},
    }
    event = nio.UnknownEvent.from_dict(source)
    assert isinstance(event, nio.UnknownEvent)
    event.source["content"] = {"run": card["run_id"], "node": card["node_id"], "m.relates_to": relation, **content}
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("run_id", ["\ud800", 7, "not-a-run-id"], ids=["surrogate", "non-string", "invalid"])
async def test_answer_event_with_invalid_run_id_skips_the_store(stack: WorkflowStack, run_id: object) -> None:
    """Malformed answer run IDs never reach the SQLite lookup."""
    card = {"run_id": stack.run_id, "node_id": "n1", "card_event_id": "$question"}
    event = _answer_event(card, {"run": run_id, "option": "Yes"})
    room = nio.MatrixRoom(_ROOM, "@mindroom_watcher:example.test")

    with patch.object(stack.store, "get_run", wraps=stack.store.get_run) as lookup:
        outcome = await handle_workflow_answer(
            room,
            event,
            agent_name=stack.context.agent_name,
            engine=lambda: stack.engine,
        )

    assert outcome is None
    lookup.assert_not_called()


@pytest.mark.asyncio
async def test_answer_event_answers_the_card_and_a_rejected_one_gets_the_rejection_event(stack: WorkflowStack) -> None:
    """A client's answer event names the run, the node and the card; one that does not count is told why, once."""
    run = stack.store.get_run(stack.run_id)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    stack.store.update_run(run.run_id, run.epoch, turn_restrictions=restrictions)
    card = await _ask(stack)
    expected_policy = restrictions.to_dict()
    assert _posts(stack)[0][1][TURN_RESTRICTIONS_KEY] == expected_policy
    room = nio.MatrixRoom(_ROOM, "@mindroom_watcher:example.test")
    handle = {"agent_name": stack.context.agent_name, "engine": lambda: stack.engine}

    # Every bot in the room gets the event: only the bot that serves the run acts on it.
    assert (
        await handle_workflow_answer(room, _answer_event(card, {"option": "Yes"}), **{**handle, "agent_name": "x"})
        is None
    )
    assert await handle_workflow_answer(room, _answer_event(card, {"option": "Maybe"}), **handle) == "not_an_option"
    rejected = [content for _, kind, content in _room(stack).events if kind == WORKFLOW_ANSWER_REJECTED_EVENT_TYPE]
    assert rejected == [
        {
            "run": stack.run_id,
            "node": "n1",
            "reason": "not_an_option",
            TURN_RESTRICTIONS_KEY: expected_policy,
            "m.relates_to": {"rel_type": "m.thread", "event_id": _THREAD, "m.in_reply_to": {"event_id": "$answer"}},
        },
    ]
    assert await handle_workflow_answer(room, _answer_event(card, {"option": "No"}), **handle) == "accepted"
    assert await stack.result("@0", "ask", _DEPLOY) == "No"
    edit = _room(stack).events[-1][2]
    assert edit[TURN_RESTRICTIONS_KEY] == edit["m.new_content"][TURN_RESTRICTIONS_KEY] == expected_policy
    assert await handle_workflow_answer(room, _answer_event(card, {"option": "Yes"}), **handle) == "already_answered"


@pytest.mark.asyncio
@pytest.mark.parametrize("via_matrix", [True, False], ids=["matrix", "command"])
async def test_question_answer_does_not_block_on_store_io(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    *,
    via_matrix: bool,
) -> None:
    """The Matrix answer event and !answer both reach the stored question without on-loop I/O."""
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        try:
            stack.show()
            await stack.start()
            card = await _ask(stack)
            with assert_workflow_store_off_loop(stack.store, monkeypatch):
                if via_matrix:
                    outcome = await handle_workflow_answer(
                        nio.MatrixRoom(_ROOM, "@mindroom_watcher:example.test"),
                        _answer_event(card, {"option": "No"}),
                        agent_name=stack.context.agent_name,
                        engine=lambda: stack.engine,
                    )
                    assert outcome == "accepted"
                else:
                    reply = await answer_command(
                        stack.engine,
                        room_id=_ROOM,
                        thread_id=_THREAD,
                        sender=_ALICE,
                        text="2",
                    )
                    assert reply == f"Answered {question_id(stack.run_id, 1, 1)}: No."
            assert await stack.result("@0", "ask", _DEPLOY) == "No"
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_answer_event_is_for_the_bot_that_serves_the_run(stack: WorkflowStack) -> None:
    """A run of a team's member is served by the team's bot: that bot posted the card, and acts on its answers."""
    card = await _ask(stack)
    room = nio.MatrixRoom(_ROOM, "@mindroom_crew:example.test")
    handle = {"agent_name": stack.context.agent_name, "engine": lambda: stack.engine}
    stack.engine.served_by = lambda _run: "crew"

    assert await handle_workflow_answer(room, _answer_event(card, {"option": "Yes"}), **handle) is None
    crew = {**handle, "agent_name": "crew"}
    assert await handle_workflow_answer(room, _answer_event(card, {"option": "Yes"}), **crew) == "accepted"


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["revoked", "pending"])
async def test_answer_counts_only_while_the_requester_has_access(stack: WorkflowStack, access: str) -> None:
    """An answer is an act of the run: without its owner's access as it is now, no event and no `!answer` settles it."""
    card = await _ask(stack)
    qid = question_id(stack.run_id, 1, 1)
    room = nio.MatrixRoom(_ROOM, "@mindroom_watcher:example.test")
    handle = {"agent_name": stack.context.agent_name, "engine": lambda: stack.engine}
    stack.access = access  # type: ignore[assignment]

    assert await handle_workflow_answer(room, _answer_event(card, {"option": "Yes"}), **handle) == "no_longer_open"
    here = {"room_id": _ROOM, "thread_id": _THREAD, "sender": _ALICE}
    assert await answer_command(stack.engine, text="1", **here) == f"Question {qid} is no longer open."

    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")
    assert [kind for _, kind, _ in _room(stack).events] == ["m.room.message"]
    stack.access = None
    assert await _answer(stack, card, option="Yes") == "accepted"


@pytest.mark.asyncio
async def test_notice_that_a_homeserver_refuses_once_is_sent_again_by_the_same_send(stack: WorkflowStack) -> None:
    """A send that fails is tried again after a wait, so a homeserver that restarts loses no notice of a run."""
    room, run = _room(stack), stack.store.get_run(stack.run_id)
    said = notice(run, "The run asks.", WORKFLOW_QUESTION_CONTENT_KEY, {})
    room.refuse_sends = True

    async def accept_soon() -> None:
        await asyncio.sleep(0.01)
        room.refuse_sends = False

    accepting = asyncio.create_task(accept_soon())
    assert await send_notice(room.client, run, said, retries=(0.05,)) == room.events[0][0]
    await accepting
    room.refuse_sends = True
    assert await send_notice(room.client, run, said, retries=(0.0,)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "delays"), [("answered", [0.5, 2.0]), ("cancelled", [])])
async def test_only_answered_question_edits_retry(stack: WorkflowStack, status: str, delays: list[float]) -> None:
    """A refused answer edit backs off and retries, but a cancellation edit is best effort once."""
    card = await _ask(stack)
    room = _room(stack)
    room.client.room_send.reset_mock()
    room.refuse_sends = True
    wait = AsyncMock()
    with patch("mindroom.workflow_runs.answers.asyncio", wraps=asyncio, sleep=wait):
        if status == "answered":
            assert await _answer(stack, card, option="Yes") == "accepted"
        else:
            await stack.engine.cancel(stack.run_id, reason="Stopped.")

    assert room.client.room_send.await_count == 1 + len(delays)
    for attempt in room.client.room_send.await_args_list:
        edit = attempt.kwargs["content"]
        assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": card["card_event_id"]}
        assert edit["m.new_content"][WORKFLOW_QUESTION_CONTENT_KEY]["status"] == status
    assert [call.args[0] for call in wait.await_args_list] == delays


@pytest.mark.asyncio
async def test_question_whose_card_was_not_posted_takes_no_answer(stack: WorkflowStack) -> None:
    """Nobody was shown a question without a card: an answer that names no card settles nothing, nor does `!answer`."""
    _room(stack).refuse_sends = True
    with pytest.raises(Exception, match="could not be posted"):
        await stack.submit("@0", "ask", _DEPLOY)
    assert _room(stack).client.room_send.await_count == 1
    _room(stack).refuse_sends = False
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    here = {"sender": _ALICE, "room_id": _ROOM, "thread_id": _THREAD}
    card = {"run_id": stack.run_id, "node_id": f"n{node.seq}", "card_event_id": None, **here}

    assert await _answer(stack, card, option="Yes") == "no_longer_open"
    assert await answer_command(stack.engine, text="1", **here) == "No open question for you in this thread."
    assert not await stack.engine.answer(stack.run_id, "@0", node.generation, "Yes")

    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")


@pytest.mark.asyncio
async def test_question_and_answer_of_any_length_keep_the_card_one_event(tmp_path: Path) -> None:
    """The card shows the start of a long question and of a long answer, so it can be sent; the call keeps both."""
    long = {"question": "Why? " * 14_000, "options": None}
    with workflow_stack(tmp_path, require_approval=()) as stack:
        room = stack.show(encrypted=True) and _room(stack)
        await stack.start()
        card = await _ask(stack, "@0", long)
        asked = _cards(stack)[-1]["text"]

        assert await _answer(stack, card, text="X" * 26_000) == "accepted"

        closed = _cards(stack)[-1]
        assert (len(asked), asked[-15:], asked[:10]) == (2000, "... [truncated]", "Why? Why? ")
        assert (closed["status"], len(closed["answer"]), closed["answer"][-15:]) == ("answered", 500, "... [truncated]")
        assert all(room.encrypted_size(content) <= 65_536 for _, _, content in room.events)
        assert await stack.result("@0", "ask", long) == "X" * 26_000
        await stack.engine.close()


@pytest.mark.asyncio
async def test_question_with_escaped_accepted_options_keeps_open_and_closed_cards_one_event(tmp_path: Path) -> None:
    """Any accepted options fit in one encrypted event both when posted open and when edited answered or cancelled."""
    options = ["\x01" * 198 + f"{index:02d}" for index in range(20)]
    request = {"question": "Which?", "options": options}
    with workflow_stack(tmp_path, require_approval=()) as stack:
        room = stack.show(encrypted=True) and _room(stack)
        await stack.start()
        card = await _ask(stack, "@0", request)
        assert _cards(stack)[-1]["options"] == options

        assert await _answer(stack, card, option=options[0]) == "accepted"
        assert len(room.events) == 2
        assert _cards(stack)[-1]["status"] == "answered"
        assert await stack.result("@0", "ask", request) == options[0]

        await _ask(stack, "@1", request)
        await stack.engine.cancel(stack.run_id, reason="Stopped.")
        assert len(room.events) == 4
        assert _cards(stack)[-1]["status"] == "cancelled"
        assert all(room.encrypted_size(content) <= 65_536 for _, _, content in room.events)
        await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [[f"Option {number}" for number in range(21)], ["Yes", "é" * 101]])
async def test_options_that_a_card_cannot_show_whole_are_refused_before_the_call_waits(
    stack: WorkflowStack,
    options: list[str],
) -> None:
    """An answer is an option's own text, so a card cannot cut one short: such a question is not asked at all."""
    with pytest.raises(WorkflowRunStoreError, match="at most 20 options of at most 200 bytes each"):
        await stack.submit("@0", "ask", {"question": "Which?", "options": options})

    assert (stack.store.get_node(stack.run_id, "@0"), _cards(stack)) == (None, [])
    await _ask(stack, "@0", {"question": "Which?", "options": [f"Option {number}" for number in range(20)]})


@pytest.mark.asyncio
async def test_answer_command_answers_by_id_by_number_and_alone(stack: WorkflowStack) -> None:
    """`!answer` takes an option's number or its text, for the question it names or the only one that is open."""
    await _ask(stack)
    await _ask(stack, "@1", _WHEN)
    first, second = question_id(stack.run_id, 1, 1), question_id(stack.run_id, 2, 1)
    here = {"room_id": _ROOM, "thread_id": _THREAD, "sender": _ALICE}

    several = await answer_command(stack.engine, text="2", **here)
    assert several == "Several questions are open. Use !answer <id> <answer> with the ID shown on the card."
    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")
    assert await answer_command(stack.engine, text=f"{first} 3", **here) == "Answer with one of: 1. Yes 2. No."
    assert await answer_command(stack.engine, text=f"{first} 2", **here) == f"Answered {first}: No."
    assert await answer_command(stack.engine, text=f"{first} 1", **here) == f"Question {first} is no longer open."
    assert await answer_command(stack.engine, text="q000000 1", **here) == "Question q000000 is no longer open."
    assert await answer_command(stack.engine, text="after lunch", **here) == f"Answered {second}: after lunch."
    assert await answer_command(stack.engine, text="again", **here) == "No open question for you in this thread."
    assert await answer_command(stack.engine, text="1", **{**here, "sender": "@mallory:example.test"}) == (
        "No open question for you in this thread."
    )
    assert await stack.result("@0", "ask", _DEPLOY) == "No"
    assert await stack.result("@1", "ask", _WHEN) == "after lunch"


@pytest.mark.asyncio
async def test_answer_command_does_not_answer_a_question_replaced_after_lookup(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ID the requester chose cannot answer a newer generation of that call."""
    await _ask(stack)
    run = stack.store.get_run(stack.run_id)
    saved = stack.store.get_node(run.run_id, "@0")
    assert saved is not None
    qid = question_id(run.run_id, saved.seq, saved.generation)
    replacement = replace(saved, generation=saved.generation + 1)

    def replace_before_read(run_id: str, key: str) -> WorkflowNode:
        assert (run_id, key) == (saved.run_id, saved.key)
        return stack.store.put_node(replacement, run.epoch)

    with monkeypatch.context() as patch_store:
        patch_store.setattr(stack.store, "get_node", replace_before_read)
        reply = await answer_command(stack.engine, room_id=_ROOM, thread_id=_THREAD, sender=_ALICE, text=f"{qid} 1")
    assert reply == f"Question {qid} is no longer open."
    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")


@pytest.mark.asyncio
async def test_answer_command_takes_no_id_alone_no_endless_number_and_no_id_two_questions_share(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`!answer` guesses nothing: an ID without an answer, a number no option has, or an ID that names two questions."""
    await _ask(stack, "@0", _WHEN)
    qid = question_id(stack.run_id, 1, 1)
    here = {"room_id": _ROOM, "thread_id": _THREAD, "sender": _ALICE}

    assert await answer_command(stack.engine, text=qid, **here) == "Use !answer <id> <answer>."
    assert _node_state(stack) == (WorkflowNodeState.WAITING, "user")
    await _ask(stack, "@1")
    second = question_id(stack.run_id, 2, 1)
    assert await answer_command(stack.engine, text=f"{second} {'9' * 5000}", **here) == (
        "Answer with one of: 1. Yes 2. No."
    )
    monkeypatch.setattr("mindroom.workflow_runs.answers.question_id", lambda *_call: "q000000")
    assert await answer_command(stack.engine, text="q000000 Yes", **here) == (
        "Several questions are open. Answer on the card of the one you mean."
    )
    assert _node_state(stack, "@1") == (WorkflowNodeState.WAITING, "user")


@pytest.mark.asyncio
async def test_two_runs_ask_under_different_ids_and_a_replaced_question_answers_nothing(stack: WorkflowStack) -> None:
    """A question and the one that replaces it never share an ID, nor do two runs: a late answer answers nothing."""
    first_run = stack.run_id
    await stack.start()
    other = await _ask(stack)
    stack.run_id = first_run
    old = await _ask(stack)
    assert _cards(stack)[0]["question_id"] != _cards(stack)[1]["question_id"]
    assert await _answer(stack, other, option="No") == "accepted"
    # The next attempt asks something else at the same place: another call, with a card of its own.
    stack = await stack.restart()
    await stack.recover()
    new = await _ask(stack, request={**_DEPLOY, "question": "Deploy now?"})

    replaced = [card for card in _cards(stack) if card["question_id"] == question_id(first_run, 1, 1)]
    assert [card["status"] for card in replaced] == ["open", "cancelled"]
    assert question_id(first_run, 1, 2) == _cards(stack)[-1]["question_id"]
    assert await _answer(stack, old, option="Yes") == "no_longer_open"
    assert await _answer(stack, new, option="Yes") == "accepted"


@pytest.mark.asyncio
async def test_another_lane_keeps_running_while_a_question_is_open(stack: WorkflowStack) -> None:
    """A call that waits for an answer holds no place: the run's one working place is free for the next call."""
    card = await _ask(stack)

    assert await stack.result("@1", "tool", tool_args("counter", "append", line="a")) == "appended"
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.WAITING
    assert await _answer(stack, card, option="No") == "accepted"
    assert await _answer(stack, card, option="Yes") == "already_answered"


@pytest.mark.asyncio
async def test_cancel_closes_open_cards(stack: WorkflowStack) -> None:
    """A run that ends closes its open questions: the card says so, the call ends cancelled, an answer comes late."""
    card = await _ask(stack)

    await stack.engine.cancel(stack.run_id, reason="Stopped.")

    assert (_cards(stack)[-1]["status"], _node_state(stack)[0]) == ("cancelled", WorkflowNodeState.CANCELLED)
    assert await _answer(stack, card, option="Yes") == "no_longer_open"
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.error == {"kind": "cancelled", "message": "The run ended before the question was answered."}


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", ["sdk", "view", "reattach"])
async def test_owned_question_that_cannot_be_posted_is_retried(
    stack: WorkflowStack,
    retry: Literal["sdk", "view", "reattach"],
) -> None:
    """The active view, SDK retry, or genuinely reattached caller can still post its card."""
    _room(stack).refuse_sends = True
    with pytest.raises(Exception, match="could not be posted"):
        await stack.submit("@0", "ask", _DEPLOY)
    _room(stack).refuse_sends = False

    if retry == "reattach":
        await stack.restart()
        await stack.recover()
        assert _posts(stack) == []
    if retry == "view":
        await stack.views.show(stack.run_id)
        assert len(_posts(stack)) == 1
    await _ask(stack)

    assert len(_posts(stack)) == 1


@pytest.mark.asyncio
async def test_child_question_paths_do_not_reread_run_via_run_ended(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Child-question admission and polling must check loaded run.state + is_stopping without extra get_run reads."""
    await stack.submit("@0", "value", {"op": "now"})
    parent = stack.store.get_node(stack.run_id, "@0")
    assert parent is not None

    # 1. Polling a posted child question should read the run once per poll iteration, not twice.
    card = await _ask(stack, key="@1")
    get_run_calls = 0
    original_get_run = stack.store.get_run

    def counted_get_run(run_id: str) -> WorkflowRun:
        nonlocal get_run_calls
        get_run_calls += 1
        return original_get_run(run_id)

    entered_wait = asyncio.Event()
    original_wait = stack.engine.wait_for_change

    async def tracked_wait(condition: asyncio.Condition, remaining: float | None = None) -> None:
        entered_wait.set()
        await original_wait(condition, remaining)

    monkeypatch.setattr(stack.store, "get_run", counted_get_run)
    monkeypatch.setattr(stack.engine, "wait_for_change", tracked_wait)
    waiter = asyncio.create_task(interactions._wait_child_question(stack.engine, stack.run_id, "@1"))
    await entered_wait.wait()
    assert get_run_calls == 1
    monkeypatch.setattr(stack.store, "get_run", original_get_run)
    assert await _answer(stack, card, option="Yes") == "accepted"
    assert await waiter == "Yes"

    # 2. ask_child_question on a stopping run rejects with one get_run read.
    get_run_calls = 0
    monkeypatch.setattr(stack.store, "get_run", counted_get_run)
    stack.engine._state(stack.run_id).stopping = True
    try:
        with pytest.raises(WorkflowRunStoreError, match="run ended"):
            await interactions.ask_child_question(stack.engine, stack.run_id, parent, "Stopping?", None)
        assert get_run_calls == 1
    finally:
        stack.engine._state(stack.run_id).stopping = False

    # 3. ask_child_question on a terminal run rejects with one get_run read.
    monkeypatch.setattr(stack.store, "get_run", original_get_run)
    await stack.engine.cancel(stack.run_id, reason="Stopped.")
    get_run_calls = 0
    monkeypatch.setattr(stack.store, "get_run", counted_get_run)
    with pytest.raises(WorkflowRunStoreError, match="run ended"):
        await interactions.ask_child_question(stack.engine, stack.run_id, parent, "After end?", None)
    assert get_run_calls == 1
