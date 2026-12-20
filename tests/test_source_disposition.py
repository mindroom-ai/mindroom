"""Authorship, routing, and reduction of a selected source's disposition."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.cancellation import request_task_cancel
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.constants import AGENT_AUTHORED_KEY, ROUTER_AGENT_NAME, VOICE_PREFIX
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
)
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_REACTION_RECEIVED
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.reply_scope import current_span
from mindroom.response_sources import Owned
from mindroom.turn_origin import classify_turn_origin
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import FixedReply, SourceDisposition, SourceEventMetadata, TurnRecord
from mindroom.turn_store import TurnClaim
from mindroom.turns.dispatch import run_response_action
from mindroom.turns.facts import source_disposition_for
from tests.access_schema_support import with_responder_access
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.goal_helpers import assert_completed
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _plain_request
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import drain_coalescing
from tests.test_queued_message_notify import _bot
from tests.test_reply_endings_characterization import _blocks, _dispatch_room_message, _turn
from tests.test_response_payload_preparation import _held, _preparation, _request, _target
from tests.test_turn_lifecycle_events import _publish_hooks
from tests.test_turn_rerun import _emit

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.context import ReactionReceivedContext
    from mindroom.reply_turn.request import ResponseRequest


def test_recognition_requires_the_physical_human_and_preserves_command_normalization(tmp_path: Path) -> None:
    """Lane or relay authority never substitutes for physical authorship."""
    bot = _bot(tmp_path)
    bot.config.bot_accounts = ["@automaton:localhost"]
    classify = bot._ingress_validator.classify_source
    room_id = "!room:localhost"
    human = classify("@user:localhost", {}, source_kind=VOICE_SOURCE_KIND, room_id=room_id)
    human = replace(human, mention_names=("Example Agent",))
    configured_bot = classify("@automaton:localhost", {}, room_id=room_id)
    managed = classify(bot.matrix_id.full_id, {}, room_id=room_id)
    assert source_disposition_for(human, f"{VOICE_PREFIX}@Example Agent /goal inspect") is SourceDisposition.GOAL
    assert source_disposition_for(replace(human, source_kind=EDIT_SOURCE_KIND), "/goal") is SourceDisposition.GOAL_USAGE
    for refused in (
        configured_bot,
        managed,
        replace(human, acting_requester_id="@other:localhost"),
        replace(human, aimed_at_owner=True),
        replace(human, source_kind=HOOK_DISPATCH_SOURCE_KIND),
    ):
        assert source_disposition_for(refused, "/goal inspect") is None


def test_only_surviving_classified_sources_enable_a_modifier() -> None:
    """A task sibling promotes usage only when the requesting revision survives."""
    prompts = {"$bare": "/goal", "$task": "Do something", "$blank": "  "}
    assert TurnRecord.create(tuple(prompts), source_event_prompts=prompts).disposition_for() is None
    record = TurnRecord.create(
        tuple(prompts),
        source_event_prompts=prompts,
        source_dispositions={"$bare": SourceDisposition.GOAL_USAGE},
    )
    assert record.disposition_for() is SourceDisposition.GOAL
    assert record.disposition_for(("$bare", "$blank")) is SourceDisposition.GOAL_USAGE
    assert record.disposition_for(("$task",)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sender", "marker"),
    [
        pytest.param("@user:localhost", {}, id="requester"),
        pytest.param("@other:localhost", {}, id="different-sender"),
        pytest.param("@user:localhost", {AGENT_AUTHORED_KEY: None}, id="agent-authored"),
    ],
)
@pytest.mark.parametrize(
    ("edited", "expected"),
    [
        ("inspect normally", None),
        ("/goal inspect the report", SourceDisposition.GOAL),
        ("!goal", SourceDisposition.GOAL_USAGE),
    ],
)
async def test_route_picks_prompt_and_disposition_from_the_same_authorized_revision(
    tmp_path: Path,
    sender: str,
    marker: dict[str, object],
    edited: str,
    expected: SourceDisposition | None,
) -> None:
    """A newer edit replaces both fields only when the requester wrote it themselves."""
    bot = _bot(tmp_path)
    target = _target(thread_id="$thread")
    commit = AsyncMock(return_value={"test": "new revision"})
    preparation = replace(_preparation(target), authored_route_sender="@user:localhost", commit_routed_edit=commit)
    source = replace(_held("$first", edited, revision="$edit"), sender=sender)
    source.content.update(marker)
    request = replace(
        _request(target, preparation, thread_history=[source], prompt_source_event_ids=("$first",)),
        disposition=SourceDisposition.GOAL if expected is not SourceDisposition.GOAL else None,
    )
    refreshed = await bot._request_payload_preparer.refresh_route(request)
    if sender == "@user:localhost" and not marker:
        assert refreshed.prompt == edited
        assert refreshed.disposition is expected
        commit.assert_awaited_once_with(prompt=edited, revision=(2000, "$edit"), disposition=expected)
    else:
        assert refreshed.prompt == "raw prompt"
        assert refreshed.disposition is request.disposition
        commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_does_not_apply_a_goal_receipt_to_a_newer_routed_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed edit keeps the delivery identity but opens a new goal obligation."""
    reached = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [calls(tool_call("complete_goal", "finish", status="achieved")), [_blocks(reached)]]},
    )
    target = _target()
    store = turn.bot._turn_store
    pending = await store.record_pending_turn(
        TurnRecord.create(
            ("$event",),
            discovery_event_ids=("$first",),
            conversation_target=target,
            source_event_prompts={"$event": "/goal inspect the draft"},
            source_dispositions={"$event": SourceDisposition.GOAL},
            source_event_metadata={"$event": SourceEventMetadata("@user:localhost", discovery_event_id="$first")},
        ),
    )
    assert pending is not None
    dispatcher = unwrap_extracted_collaborator(turn.bot._turn_dispatcher)
    preparation = replace(
        _preparation(target, prompt="/goal inspect the draft"),
        authored_route_sender="@user:localhost",
        commit_routed_edit=partial(dispatcher._commit_routed_edit, pending.record, "$first"),
    )
    request = replace(
        _request(target, preparation, thread_history=[], prompt_source_event_ids=("$first",)),
        disposition=SourceDisposition.GOAL,
        matrix_run_metadata=store.build_run_metadata(pending.record),
    )
    task = asyncio.create_task(turn.runner.generate_response(replace(request, payload_preparation=None)))
    await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    request_task_cancel(task, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await task
    [run] = turn.agent_runs()
    assert_completed(run, request.owner_run_invocation, "inspect the draft")

    edited = _held("$first", "/goal inspect the revised report", revision="$edit")
    refreshed = await turn.bot._request_payload_preparer.refresh_route(replace(request, thread_history=[edited]))
    assert refreshed.prompt == edited.body
    assert refreshed.sources.delivery_id == request.sources.delivery_id
    assert refreshed.owner_run is None
    recovery = await turn.runner.deps.state_writer.recover_interrupted_turn(
        execution_identity=None,
        scope=turn.runner.deps.state_writer.history_scope(),
        session_id=target.session_id,
        event_ids={"$event"},
        natively=True,
        owner_run_invocation=refreshed.owner_run_invocation,
    )
    assert recovery.attempts == [run.run_id]
    assert recovery.owner_run is None
    assert refreshed.owner_run_invocation != request.owner_run_invocation


@pytest.mark.asyncio
async def test_a_route_edited_to_fixed_branches_under_lock_before_any_model_setup(tmp_path: Path) -> None:
    """The route refresh precedes title and model setup and retains the reply claim."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    target = _target(thread_id="$thread")
    source = _held("$first", "/goal", revision="$edit")
    title = AsyncMock()
    preparation = replace(
        _preparation(target),
        authored_route_sender="@user:localhost",
        on_model_response_selected=title,
    )
    request = _request(target, preparation, thread_history=[source], prompt_source_event_ids=("$first",))

    async def settle(fixed_request: ResponseRequest, reply: FixedReply, *, response_kind: str) -> None:
        assert response_kind == "ai"
        assert runner.lifecycle_coordinator.has_active_response_for_target(target)
        assert current_span() is not None
        assert fixed_request.prompt == source.body
        assert reply == SourceDisposition.GOAL_USAGE.fixed_reply

    with (
        patch.object(runner.locked, "refresh_model_history", side_effect=lambda request, **_: request),
        patch.object(runner, "_settle_fixed_reply", side_effect=settle) as deliver,
        patch.object(bot._request_payload_preparer, "prepare") as prepare_model,
    ):
        await runner.generate_response(request)

    deliver.assert_awaited_once()
    prepare_model.assert_not_called()
    title.assert_not_called()


@pytest.mark.asyncio
async def test_a_route_edited_from_bare_goal_installs_its_mid_turn_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare routed goal gains the configured Auto judge when a locked refresh turns it into a task."""
    target = _target(thread_id="$thread")
    echo = AsyncMock()
    preparation = replace(
        _preparation(target, prompt="/goal"),
        authored_route_sender="@user:localhost",
        on_model_response_selected=echo,
    )
    request = _request(target, preparation, thread_history=[], prompt_source_event_ids=("$first",))
    request = replace(
        request,
        response_envelope=replace(
            request.response_envelope,
            body="/goal",
            origin=classify_turn_origin(
                transport_sender_id="@mindroom_router:localhost",
                requester_id="@user:localhost",
                sender_entity_name=ROUTER_AGENT_NAME,
                requester_entity_name=None,
                source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                original_sender="@user:localhost",
                trusted_user_relay=True,
                routed=True,
            ),
        ),
        disposition=SourceDisposition.GOAL_USAGE,
    )
    source = _held("$first", "/goal inspect the report", revision="$edit")
    judge_installed: list[bool] = []

    async def observe_active_reply() -> None:
        echo.assert_awaited_once()
        judge_installed.append(turn.runner.lifecycle_coordinator.visible_progress_callback(target) is not None)

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        scripts={
            "default": [
                [Await(observe_active_reply), *calls(tool_call("complete_goal", "finish", status="achieved"))],
                answer("Report checked."),
            ],
        },
    )
    turn.bot.config.judgments["default"] = LLMJudgmentConfig(provider="llm", model="default")
    turn.bot.config.defaults.mid_turn = MidTurnConfig()
    monkeypatch.setattr(
        turn.runner.deps.resolver,
        "fetch_thread_history",
        AsyncMock(return_value=ThreadHistoryResult([source], is_full_history=True)),
    )

    assert await turn.runner.generate_response(request) == Owned()

    assert judge_installed == [True]
    first, _ = turn.models["default"].requests
    assert source.body in first.messages[-1].get_content_string()
    assert turn.homeserver.bodies[-1] == "Report checked."


@pytest.mark.asyncio
async def test_goal_usage_claim_is_replayed_once_and_the_original_is_editable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disposition usage reply owns one final event; editing the source regenerates on that event."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Edited answer.")]})
    target = _target()
    base = _plain_request(target)
    request = replace(
        base,
        prompt="/goal",
        response_envelope=replace(base.response_envelope, body="/goal"),
        disposition=SourceDisposition.GOAL_USAGE,
    )
    action = ResponseAction(kind="individual")
    claim = await turn.bot._turn_store.get_turn_record("$event")
    assert claim is not None
    handle = await turn.bot._turn_store.claim(claim)
    assert isinstance(handle, TurnClaim)
    turn.homeserver.hold_text = "Usage: /goal <task>."
    task = turn.runner.inbox.track_inbox_response(
        run_response_action(turn.runner, request, action),
        name="fixed-reply",
        room_id=target.room_id,
        recovery_proof_ready=AsyncMock(return_value=True),
        claim=handle,
    )
    try:
        await asyncio.wait_for(turn.homeserver.held.wait(), timeout=5)
        assert turn.bot._turn_store.has_live_turn_claim("$event")
    finally:
        turn.homeserver.release.set()
    assert await task == Owned()
    first = await turn.reply()
    assert first.event_id is not None
    assert turn.models["default"].requests == []
    await run_response_action(turn.runner, request, action)
    assert turn.homeserver.bodies == ["Usage: /goal <task>."]

    room = nio.MatrixRoom(target.room_id, turn.bot.matrix_id.full_id)
    edit = nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "sender": request.user_id,
            "event_id": "$edit",
            "origin_server_ts": 2,
            "room_id": target.room_id,
            "content": {
                "msgtype": "m.text",
                "body": "* Please answer",
                "m.new_content": {"msgtype": "m.text", "body": "Please answer"},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$event"},
            },
        },
    )
    dispatcher = turn.bot._journal_dispatcher
    dispatcher.release_turn_replay()
    await admit_dispatch_event(dispatcher, room, edit, EventKind.MESSAGE, EventClass.ACTIONABLE)
    await dispatcher.drain_once()
    await turn.runner.inbox.wait_for_source_owned_inbox_responses()

    assert (await turn.reply()).event_id == first.event_id
    assert turn.homeserver.bodies[-1] == "Edited answer."
    assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == first.event_id


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", ["edit", "rerun", "bare-goal"])
async def test_unlisted_room_mention_stays_a_policy_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    follow_up: str,
) -> None:
    """A joined but unlisted agent refuses the source without offering a way to run it later."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("Oops")]})
    bot = turn.bot
    room = bot.client.rooms[_target().room_id]
    bot.config.agents["general"].rooms = []
    bot.config.agents["writer"].rooms = [room.room_id]
    with_responder_access(bot.config, "general", users=["@user:localhost"])
    for member in (bot.matrix_id.full_id, "@mindroom_writer:localhost", "@user:localhost"):
        room.add_member(member, None, None)
    room.members_synced = True
    bot._journal_dispatcher.release_turn_replay()

    body = "/goal" if follow_up == "bare-goal" else "Please answer."
    await _dispatch_room_message(
        turn,
        "$event",
        2,
        {"msgtype": "m.text", "body": body, "m.mentions": {"user_ids": [bot.matrix_id.full_id]}},
    )
    await drain_coalescing(bot)
    if follow_up == "bare-goal":
        # An unlisted agent cannot claim a command, even one explicitly aimed at it.
        assert turn.models["default"].requests == []
        assert not turn.homeserver.bodies
        return
    refusal = await turn.reply()
    assert refusal.event_id is not None
    [notice] = turn.homeserver.bodies
    assert "I'm not one of its agents" in notice

    if follow_up == "edit":
        await _dispatch_room_message(
            turn,
            "$edit",
            3,
            {
                "msgtype": "m.text",
                "body": "* Please answer this instead.",
                "m.new_content": {"msgtype": "m.text", "body": "Please answer this instead."},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$event"},
            },
        )
        await drain_coalescing(bot)
    elif follow_up == "rerun":
        statuses: list[str] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def rerun(ctx: ReactionReceivedContext) -> None:
            statuses.append((await ctx.request_rerun()).status)

        _publish_hooks(bot, [rerun])
        await _emit(bot, refusal.event_id, journal=True)
        assert statuses == ["unsupported_target"]

    await turn.runner.inbox.wait_for_source_owned_inbox_responses()
    assert turn.models["default"].requests == []
    assert turn.homeserver.bodies == [notice]
    record = await bot._turn_store.get_turn_record("$event")
    assert record is not None
    assert record.history_scope is None
