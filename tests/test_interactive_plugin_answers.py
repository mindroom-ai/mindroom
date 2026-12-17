"""Trusted plugin answers claim the very same Matrix prompt as on-room replies."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from aiohttp import web
from nio import crypto

from mindroom import response_runner
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot_runtime_view import RunPhase
from mindroom.coalescing.batch import PendingEvent, requester_coalescing_key
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.load_attempt import ConfigLoad
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.event_journal.history_recovery import HistoryRecoveryState
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker
from mindroom.event_journal.models import DeliveryProjectionPendingError, EventClass, EventKind, SemanticConsumer
from mindroom.event_journal.store import EventJournalStore
from mindroom.goal_admission import admit_goal
from mindroom.hooks.decorators import hook
from mindroom.interactive_models import (
    INTERACTIVE_PROMPT_KEY,
    interactive_answer_delivery_id,
    interactive_prompt_from_content,
)
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.server_features import STRICT_FILTERED_STATE_FEATURE
from mindroom.matrix_content_keys import DURABLE_DELIVERY_ID_KEY, INTERACTIVE_ANSWER_EVENT_TYPE
from mindroom.plugin_api import InteractiveAnswerRefusedError, InteractiveAnswerResult, answer_interactive_question
from mindroom.reply_lifecycle import ReplyState, WriteStage
from mindroom.response_sources import ResponseSources, Unclaimed, UnclaimedReason
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.invocation import ToolCall
from mindroom.tool_system.plugin_actions import bind_plugin_runtime
from mindroom.turns.facts import IngressFacts
from tests.access_schema_support import joined_members_response
from tests.approval_continuation_helpers import approval_continuation
from tests.bot_helpers import unique_room_send_responses
from tests.contacts.test_admission import CAROL, CONTACT_ROOM, _contact, _setup
from tests.contacts.test_turns import _bot as _contact_bot
from tests.journal_helpers import record_room_history_recovery
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import pause_shown_reply, paused_for_approval
from tests.response_runner_helpers import _bot, streamed_answer
from tests.runtime_fixture_helpers import _make_room_get_event_response
from tests.support.config_reload import swap_fleet_bot
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.test_event_journal_store import (
    admit,
    interactive_edit,
    interactive_prompt,
    message,
    projection,
    reaction_content,
    sidecar,
)
from tests.test_generated_agents import CO_OWNER, OWNER
from tests.test_matrix_room_state_read import authorization_state_client

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.config.main import Config
    from mindroom.event_journal.interactive_questions import QuestionOwner
    from mindroom.event_journal.models import JournalEvent, MatrixDelivery
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.event_journal.turn_rows import PendingTurn
    from mindroom.hooks.context import ConfigReloadedContext
    from mindroom.orchestration.config_updates import ConfigUpdatePlan
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.turn_record import TurnRecord
    from tests.runtime_fakes import ReadyRuntime

pytestmark = pytest.mark.asyncio

_ROOM = "!room:localhost"
_REQUESTER = "@user:localhost"
_BRIDGE = "@bridge:localhost"
_NEWCOMER = "@newcomer:localhost"
_QUESTION = "$question"
_THREAD = "$root"
_HISTORY_ERROR = "Unable to verify interactive question room history visibility"
_redaction_targets = pytest.mark.parametrize("target", ["$revision", _QUESTION], ids=["edit", "logical-question"])


@pytest.fixture(autouse=True)
def _unbind_plugin_runtime() -> Iterator[None]:
    yield
    bind_plugin_runtime(None)


def _serve(bot: AgentBot, room_id: str, *joined: str) -> AsyncMock:
    bot.running = True
    bot._first_sync_done = True
    bind_plugin_runtime(bot.orchestrator)
    client = cast("AsyncMock", bot.client)
    bot._sending_device_id = client.device_id
    client.joined_members.return_value = joined_members_response(room_id, bot.matrix_id.full_id, *joined)
    _set_power(client, room_id)
    unique_room_send_responses(client)
    return client


def _member(
    user_id: str,
    ts: int = 1000,
    *,
    membership: str = "join",
    replaces: str | None = None,
) -> dict[str, object]:
    return {
        "type": "m.room.member",
        "state_key": user_id,
        "sender": user_id,
        "event_id": f"${membership}-{ts}-{user_id}",
        "origin_server_ts": ts,
        "content": {"membership": membership},
        "unsigned": {"replaces_state": replaces} if replaces is not None else {},
    }


def _set_power(
    client: AsyncMock,
    room_id: str,
    *,
    levels: dict[str, object] | None = None,
    encrypted: bool = False,
    member_events: tuple[dict[str, object], ...] | None = None,
    history: tuple[str, int] | None = None,
) -> None:
    creator = "@creator:localhost"
    events: list[dict[str, object]] = []
    policies: list[tuple[str, dict[str, object], int]] = [
        ("m.room.create", {"room_version": "12"}, 1),
        ("m.room.power_levels", levels or {}, 2),
    ]
    if encrypted:
        policies.append(("m.room.encryption", {}, 3))
    if history is not None:
        policies.append(("m.room.history_visibility", {"history_visibility": history[0]}, history[1]))
    for event_type, content, ts in policies:
        events.append(
            {
                "type": event_type,
                "state_key": "",
                "sender": creator,
                "event_id": f"${event_type}",
                "origin_server_ts": ts,
                "content": content,
            },
        )
    if member_events is None:
        member_events = tuple(_member(member.user_id) for member in client.joined_members.return_value.members)
    events.extend(member_events)
    client.room_get_state.return_value = nio.RoomGetStateResponse(events=events, room_id=room_id)
    client.room_get_state_event.return_value = (
        nio.RoomGetStateEventResponse({}, "m.room.encryption", "", room_id)
        if encrypted
        else nio.RoomGetStateEventError("Not encrypted", "M_NOT_FOUND", http_status=404)
    )


def _newcomer_room(
    tmp_path: Path,
    *,
    events_default: int,
    encrypted: bool,
    history: str | None = None,
) -> tuple[AgentBot, AsyncMock]:
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER, _NEWCOMER)
    replaces = "$invite" if history == "invited" else None
    if replaces is not None:
        invite = _member(_NEWCOMER, 1500, membership="invite") | {"event_id": replaces, "sender": _REQUESTER}
        client.room_get_event.side_effect = lambda *_: nio.RoomGetEventResponse.from_dict(invite)
    _set_power(
        client,
        _ROOM,
        levels={
            "users": {_REQUESTER: 50, bot.matrix_id.full_id: 50},
            "events_default": events_default,
            "events": {"m.reaction": events_default},
        },
        member_events=(
            _member(bot.matrix_id.full_id),
            _member(_REQUESTER),
            _member(_NEWCOMER, 2500, replaces=replaces),
        ),
        encrypted=encrypted,
        history=(history, 1) if history is not None else None,
    )
    return bot, client


async def _prompt(bot: AgentBot, room_id: str = _ROOM, *, thread_id: str | None = _THREAD) -> None:
    store = bot.journal_principal()
    await admit(store, "$turn", room_id=room_id, thread_id=thread_id, sender=_REQUESTER)
    await admit(
        store,
        _QUESTION,
        room_id=room_id,
        thread_id=thread_id,
        ts=2000,
        sender=bot.matrix_id.full_id,
        event_class=EventClass.CONTEXT_ONLY,
        content={
            "msgtype": "m.text",
            "body": "Choose a color",
            INTERACTIVE_PROMPT_KEY: {
                "creator_agent": bot.agent_name,
                "source_event_id": "$turn",
                "question_text": "Choose a color",
                "options": {"1": "blue", "2": "red", "🔵": "blue", "🔴": "red"},
                "option_labels": {"1": "Blue", "2": "Red", "🔵": "Blue", "🔴": "Red"},
            },
        },
    )
    await store.settle("$turn")


def _assert_receipt(client: AsyncMock, answerer: str, *, revision: str, key: str) -> None:
    client.room_send.assert_awaited_once()
    call = client.room_send.await_args.kwargs
    assert call["message_type"] == INTERACTIVE_ANSWER_EVENT_TYPE
    content = {key: value for key, value in call["content"].items() if key != DURABLE_DELIVERY_ID_KEY}
    assert content == {
        "version": 1,
        "m.relates_to": {"rel_type": "m.reference", "event_id": _QUESTION},
        "revision_event_id": revision,
        "selection_key": key,
        "answerer_user_id": answerer,
        "io.mindroom.suppress_push": True,
    }


def _served_bot(tmp_path: Path) -> tuple[AgentBot, AsyncMock]:
    bot = _bot(tmp_path)
    return bot, _serve(bot, _ROOM, _REQUESTER)


async def _served_prompt(tmp_path: Path) -> tuple[AgentBot, AsyncMock]:
    bot, client = _served_bot(tmp_path)
    await _prompt(bot)
    return bot, client


async def _click(option: int = 1, *, revision: str = _QUESTION, user: str = _REQUESTER) -> InteractiveAnswerResult:
    """Click a button on this journey's logical question, defaulting to the original revision."""
    return await answer_interactive_question(_QUESTION, option, revision_event_id=revision, acting_user_id=user)


async def _drain_selections(bot: AgentBot) -> None:
    await bot._coalescing_gate.drain_all()
    await bot._response_runner.inbox.wait_for_source_owned_inbox_responses()


def _requester_facts() -> IngressFacts:
    return IngressFacts(
        physical_sender=_REQUESTER,
        physical_sender_is_human=True,
        source_kind=MESSAGE_SOURCE_KIND,
        lane_requester_id=_REQUESTER,
    )


async def test_single_agent_concurrent_answer_receipt_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One winner queues a restartable human turn, replies in-thread, and binds an existing goal."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    bot = _bot(tmp_path, journal_store=store)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    with pytest.raises(ValueError, match="current interactive question"):
        await answer_interactive_question(_QUESTION, 3, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    first, second = await asyncio.gather(
        *(
            answer_interactive_question(_QUESTION, 2, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
            for _ in range(2)
        ),
    )
    assert {first.status, second.status} == {"answered", "already_answered"}
    (winner,) = (result for result in (first, second) if result.status == "answered")
    assert (winner.selected_key, winner.selected_label, winner.selected_value) == ("2", "Red", "red")
    _assert_receipt(client, _REQUESTER, revision=_QUESTION, key="2")
    await store.close()

    restarted_store = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=restarted_store)
        restarted.config.agents[restarted.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
        recovered_client = _serve(restarted, _ROOM, _REQUESTER)
        principal = restarted.journal_principal()
        (source,) = await principal.pending()
        assert source.kind is EventKind.INTERACTIVE_ANSWER
        goal = await restarted_store.goals.start(
            _ROOM,
            _THREAD,
            owner_entity=restarted.agent_name,
            owner_entity_kind="agent",
            requester_id=_REQUESTER,
            objective="Choose a color",
            invocation="earlier",
            reply_id="start",
        )
        assert goal is not None
        assert await restarted_store.goals.change(goal, "wait", "pending")
        runner = unwrap_extracted_collaborator(restarted._response_runner)
        generated = AsyncMock(return_value=Unclaimed(UnclaimedReason.DECLINED))
        monkeypatch.setattr(runner, "generate_response", generated)
        await restarted._journal_dispatcher.drain_once()
        await restarted._journal_dispatcher.drain_once()
        await _drain_selections(restarted)
        generated.assert_awaited_once()
        request: ResponseRequest = generated.await_args.args[0]
        assert request.response_envelope.origin.may_answer_interactive_prompt
        assert request.response_envelope.origin.transport_sender_id == _REQUESTER
        assert request.history_boundary_event_id == source.event_id
        assert request.visible_event_ids == ()
        assert request.interactive_prompt_source_event_id == "$turn"
        assert request.response_envelope.target.reply_to_event_id == _QUESTION
        assert "red" in request.prompt
        bound, refusal = await admit_goal(
            restarted_store.goals,
            request,
            entity=restarted.agent_name,
            kind="agent",
            reply_id="answer",
            max_wakes=0,
        )
        assert refusal is None
        assert bound.owner_run is not None
        assert not await principal.is_pending(source.event_id)
        recovered_client.room_send.assert_awaited()
    finally:
        await restarted_store.close()


async def test_cancelled_plugin_answer_dispatches_the_committed_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the caller after commit must not strand its turn in an idle room."""
    bot, _client = await _served_prompt(tmp_path)
    principal = bot.journal_principal()
    claim = AsyncMock(wraps=principal.claim_plugin_answer)
    dispatcher = bot._journal_dispatcher
    wake = dispatcher._worker._wake
    wait_for_wake = wake.wait
    idle, dispatched = asyncio.Event(), asyncio.Event()

    async def observe_idle() -> bool:
        if not wake.is_set():
            idle.set()
        return await wait_for_wake()

    async def cancel_after_commit(**kwargs: object) -> None:
        assert not isinstance(await claim(**kwargs), str)
        caller = asyncio.current_task()
        assert caller is not None
        caller.cancel()
        await asyncio.sleep(0)

    async def generate(request: ResponseRequest) -> Unclaimed:
        assert "blue" in request.prompt
        dispatched.set()
        return Unclaimed(UnclaimedReason.DECLINED)

    runner = unwrap_extracted_collaborator(bot._response_runner)
    monkeypatch.setattr(wake, "wait", observe_idle)
    monkeypatch.setattr(type(principal), "claim_plugin_answer", AsyncMock(side_effect=cancel_after_commit))
    monkeypatch.setattr(runner, "generate_response", generate)
    dispatcher.release_turn_replay()
    dispatcher.start()
    try:
        await asyncio.wait_for(idle.wait(), timeout=3)
        caller = asyncio.create_task(
            answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER),
        )
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(dispatched.wait(), timeout=3)
    finally:
        await _drain_selections(bot)
        await dispatcher.stop()


@pytest.mark.parametrize("encrypted", [False, True])
async def test_one_joined_alias_must_have_send_power_even_in_an_encrypted_room(tmp_path: Path, encrypted: bool) -> None:
    """An unjoined admin grants no power; the joined level-0 alias needs permission to send a cleartext reaction."""
    bot = _bot(tmp_path)
    bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    client = _serve(bot, _ROOM, _BRIDGE)
    await _prompt(bot)
    users = {_REQUESTER: 100, _BRIDGE: 0, bot.matrix_id.full_id: 50}
    levels = {"users": users, "events_default": 50, "events": {"m.reaction": 50, "m.room.encrypted": 50}}
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 12, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    client.room_send.assert_not_awaited()
    levels["events"]["m.reaction"] = 0
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    answer = await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert answer.status == "answered"
    assert answer.selected_value == "blue"
    if encrypted:
        client.room_send.assert_not_awaited()  # The cached room is still plaintext.
    else:
        _assert_receipt(client, _BRIDGE, revision=_QUESTION, key="1")
    (pending,) = await bot.journal_principal().pending()
    assert pending.sender == _BRIDGE
    assert (
        await answer_interactive_question(
            _QUESTION,
            1,
            revision_event_id=_QUESTION,
            acting_user_id="@outsider:localhost",
        )
    ).status == "not_found"
    assert (
        await answer_interactive_question(_QUESTION, 2, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "already_answered"


async def test_encrypted_answer_checks_wire_event_power(tmp_path: Path) -> None:
    """A user without reaction power needs power for the encrypted event Matrix actually receives."""
    _, client = await _served_prompt(tmp_path)
    levels = {"events": {"m.room.message": 0, "m.reaction": 50, "m.room.encrypted": 50}}
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    levels["events"].update({"m.room.message": 50, "m.room.encrypted": 0})
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"


@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
async def test_room_answer_requires_bot_power_for_the_receipt_wire_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encrypted: bool,
) -> None:
    """A legal request cannot consume a choice whose winner the owning bot cannot publish."""
    bot, client = await _served_prompt(tmp_path)
    if encrypted:
        client.rooms[_ROOM].encrypted = True
        client.olm = Mock()
        monkeypatch.setattr(crypto, "ENCRYPTION_ENABLED", True)
    wire_type = "m.room.encrypted" if encrypted else INTERACTIVE_ANSWER_EVENT_TYPE
    events = {"m.room.message": 0, "m.reaction": 0}
    levels = {"events_default": 50, "events": events}
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    with pytest.raises(InteractiveAnswerRefusedError, match="cannot publish the interactive answer receipt"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()

    # Grant only the actual wire type; both message and reaction power were already available.
    events[wire_type] = 0
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    answer = await answer_interactive_question(_QUESTION, 2, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert (answer.status, answer.selected_value) == ("answered", "red")
    _assert_receipt(client, _REQUESTER, revision=_QUESTION, key="2")


@pytest.mark.parametrize("events_default", [0, 50], ids=["can-send", "read-only"])
@pytest.mark.parametrize(
    ("encrypted", "history"),
    [(False, "joined"), (True, None), (True, "shared"), (True, "world_readable"), (True, "invited")],
    ids=["joined", "encrypted-default", "encrypted-shared", "encrypted-world-readable", "encrypted-invited"],
)
async def test_answer_does_not_reveal_a_prompt_from_before_the_requester_joined(
    tmp_path: Path,
    events_default: int,
    encrypted: bool,
    history: str | None,
) -> None:
    """Neither an invite nor a visible edit lets a newcomer answer a hidden or pre-join encrypted prompt."""
    bot, client = _newcomer_room(tmp_path, events_default=events_default, encrypted=encrypted, history=history)
    await _project_sdk_prompt(bot, edited=True)
    for option in (1, 999):
        missing = await answer_interactive_question(
            "$missing",
            option,
            revision_event_id="$missing",
            acting_user_id=_NEWCOMER,
        )
        assert missing == InteractiveAnswerResult("not_found")
        assert await _click(option, revision="$revision", user=_NEWCOMER) == missing
    client.room_send.assert_not_awaited()
    assert not await bot.journal_principal().pending()

    assert await _click(revision="$revision") == InteractiveAnswerResult("answered", "1", "Circle", "circle")
    assert await _click(revision="$revision") == InteractiveAnswerResult("already_answered")
    assert await _click(revision="$revision", user=_NEWCOMER) == InteractiveAnswerResult("not_found")
    if encrypted:
        client.room_send.assert_not_awaited()  # No plaintext receipt from the stale room cache.
    else:
        _assert_receipt(client, _REQUESTER, revision="$revision", key="1")


@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("pending_create", [False, True], ids=["projected", "pending-create"])
async def test_encryption_seen_during_send_state_refuses_before_checking_power(
    tmp_path: Path,
    pending_create: bool,
) -> None:
    """A later encrypted snapshot cannot reuse an earlier plaintext history proof."""
    bot, client = _newcomer_room(tmp_path, events_default=50, encrypted=True)
    if pending_create:
        await _pending_prompt_create(bot)
    else:
        await _prompt(bot)
    events = client.room_get_state.return_value.events
    reads: list[str | set[str]] = []

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def joined(_request: web.Request) -> web.Response:
        reads.append("joined")
        return web.json_response({"joined": {user: {} for user in (bot.matrix_id.full_id, _REQUESTER, _NEWCOMER)}})

    async def state(request: web.Request) -> web.Response:
        types = set(json.loads(request.query["io.mindroom.types"]))
        reads.append(types)
        # The history read sees plaintext; the later send-state read sees encryption enabled.
        if "m.room.member" in types:
            types = types - {"m.room.encryption"}
        return web.json_response([event for event in events if event["type"] in types])

    async def unexpected(request: web.Request) -> web.Response:
        reads.append(request.path)
        return web.json_response({"errcode": "M_NOT_FOUND", "error": "Unexpected request"}, status=404)

    async with authorization_state_client(
        versions,
        state,
        joined=joined,
        event=unexpected,
        send=unexpected,
        user_id=bot.matrix_id.full_id,
    ) as live:
        live.rooms[_ROOM] = client.rooms[_ROOM]
        bot.client = live
        assert await _click(user=_NEWCOMER) == InteractiveAnswerResult("not_found")
    assert not await bot.journal_principal().pending()
    assert reads == [
        "joined",
        {"m.room.create", "m.room.encryption", "m.room.history_visibility", "m.room.tombstone", "m.room.member"},
        {"m.room.create", "m.room.encryption", "m.room.power_levels"},
    ]


@pytest.mark.parametrize("joined_at", [1500, 2500, 3500], ids=["before-prompt", "before-edit", "after-edit"])
async def test_answer_requires_history_of_both_prompt_and_edit(tmp_path: Path, joined_at: int) -> None:
    """A visible edit does not grant access to a hidden original."""
    bot, client = _served_bot(tmp_path)
    _set_power(
        client,
        _ROOM,
        member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER, joined_at)),
        history=("joined", 1),
    )
    await _project_sdk_prompt(bot, edited=True)
    answer = await _click(revision="$revision")
    if joined_at < 2000:
        assert answer.status == "answered"
        assert answer.selected_value == "circle"
    else:
        assert answer == InteractiveAnswerResult("not_found")
        assert not await bot.journal_principal().pending()
        client.room_send.assert_not_awaited()


@pytest.mark.parametrize("invited_at", [1500, 2500], ids=["before-prompt", "after-prompt"])
async def test_answer_uses_the_invite_that_started_current_membership(tmp_path: Path, invited_at: int) -> None:
    """Invited history starts at the previous invite, not the join."""
    bot, client = await _served_prompt(tmp_path)
    invite = _member(_REQUESTER, invited_at, membership="invite") | {
        "event_id": "$invite",
        "sender": "@admin:localhost",
    }
    client.room_get_event.side_effect = [nio.RoomGetEventResponse.from_dict(invite)]
    _set_power(
        client,
        _ROOM,
        member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER, 3000, replaces="$invite")),
        history=("invited", 1),
    )
    answer = await _click()
    if invited_at < 2000:
        assert answer.status == "answered"
        assert answer.selected_value == "blue"
    else:
        assert answer == InteractiveAnswerResult("not_found")
        assert not await bot.journal_principal().pending()
        client.room_send.assert_not_awaited()


async def test_shared_history_does_not_reveal_a_prompt_from_before_the_policy_change(tmp_path: Path) -> None:
    """The shared policy does not prove that earlier events are readable."""
    bot, client = await _served_prompt(tmp_path)
    _set_power(
        client,
        _ROOM,
        member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER, 2500)),
        history=("shared", 2200),
    )
    assert await _click() == InteractiveAnswerResult("not_found")
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


async def test_answer_selects_one_alias_with_both_history_and_send_power(tmp_path: Path) -> None:
    """One identity cannot borrow another's history or send permission."""
    bot = _bot(tmp_path)
    bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
    client = _serve(bot, _ROOM, _REQUESTER, _BRIDGE)
    await _prompt(bot)
    # The bridge can send but joined too late; the canonical identity can read but not send.
    _set_power(
        client,
        _ROOM,
        levels={"users": {_BRIDGE: 50}, "events_default": 50, "events": {"m.reaction": 50}},
        member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER), _member(_BRIDGE, 2500)),
        history=("joined", 1),
    )
    with pytest.raises(InteractiveAnswerRefusedError, match="cannot answer interactive prompts"):
        await _click()
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


async def _pending_prompt_edit(bot: AgentBot, *, thread_id: str | None = _THREAD) -> dict[str, object]:
    """Stage a prompt edit whose projection is waiting on delivery."""
    principal = bot.journal_principal()
    edited = interactive_edit(_QUESTION, "Choose a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", edited[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await principal.enqueue_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        room_id=_ROOM,
        thread_id=thread_id,
        payload=edited,
        edits_event_id=_QUESTION,
    )
    return edited


@pytest.mark.parametrize("encrypted", [False, True], ids=["joined", "encrypted"])
@pytest.mark.parametrize("events_default", [0, 50], ids=["can-send", "read-only"])
async def test_pending_first_prompt_edit_is_hidden_from_newcomers(
    tmp_path: Path,
    encrypted: bool,
    events_default: int,
) -> None:
    """The first prompt can be an unacknowledged edit, but only an authorized user sees that it is pending."""
    bot, client = _newcomer_room(
        tmp_path,
        events_default=events_default,
        encrypted=encrypted,
        history=None if encrypted else "joined",
    )
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    await admit(
        principal,
        _QUESTION,
        room_id=_ROOM,
        thread_id=_THREAD,
        ts=2000,
        sender=bot.matrix_id.full_id,
        event_class=EventClass.CONTEXT_ONLY,
        content={"msgtype": "m.text", "body": "Thinking..."},
    )
    await _pending_prompt_edit(bot)
    assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
    assert (await _click(revision="$revision", user="@outsider:localhost")).status == "not_found"
    client.room_get_state.assert_not_awaited()
    assert await _click(revision="$revision", user=_NEWCOMER) == InteractiveAnswerResult("not_found")
    with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
        await _click(revision="$revision")
    client.room_get_event.assert_not_awaited()
    client.room_send.assert_not_awaited()


async def _pending_prompt_create(bot: AgentBot) -> dict[str, object]:
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    await principal.settle("$turn")
    prompt = interactive_prompt("Pick a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", prompt[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await principal.enqueue_matrix_delivery(
        delivery_id="$turn",
        stage=WriteStage.FINAL,
        room_id=_ROOM,
        thread_id=_THREAD,
        payload=prompt,
    )
    assert await principal.claim_matrix_delivery(delivery_id="$turn", stage=WriteStage.FINAL) is not None
    await principal.record_sent_prompt_event(delivery_id="$turn", stage=WriteStage.FINAL, event_id=_QUESTION)
    return prompt


def _prompt_event(ts: int) -> nio.RoomGetEventResponse:
    response = _make_room_get_event_response(_QUESTION)
    response.event.source["origin_server_ts"] = ts
    return response


@pytest.mark.parametrize("encrypted", [False, True], ids=["joined", "encrypted"])
@pytest.mark.parametrize("events_default", [0, 50], ids=["can-send", "read-only"])
async def test_pending_create_checks_event_history_before_power(
    tmp_path: Path,
    encrypted: bool,
    events_default: int,
) -> None:
    """Pending creates without a projected row use the Matrix event timestamp to avoid disclosing existence."""
    bot, client = _newcomer_room(
        tmp_path,
        events_default=events_default,
        encrypted=encrypted,
        history=None if encrypted else "joined",
    )
    await _pending_prompt_create(bot)
    client.room_get_event.side_effect = lambda *_: _prompt_event(2000)

    assert await _click(user=_NEWCOMER) == InteractiveAnswerResult("not_found")
    with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
        await _click()
    client.room_get_event.assert_awaited_with(_ROOM, _QUESTION)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize(
    ("errcode", "status"),
    [("M_NOT_FOUND", 404), ("M_FORBIDDEN", 403), ("M_UNKNOWN", 503)],
)
async def test_pending_create_fails_closed_without_matrix_timestamp(tmp_path: Path, errcode: str, status: int) -> None:
    """A hidden event looks absent; an unavailable server cannot establish visibility."""
    bot, client = _served_bot(tmp_path)
    _set_power(client, _ROOM, history=("joined", 1))
    await _pending_prompt_create(bot)
    client.room_get_event.side_effect = [nio.RoomGetEventError("Cannot read event", errcode, http_status=status)]
    if status == 503:
        with pytest.raises(RuntimeError, match=_HISTORY_ERROR):
            await _click()
    else:
        assert await _click() == InteractiveAnswerResult("not_found")
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


async def test_answer_rechecks_history_when_pending_create_is_projected_before_claim(tmp_path: Path) -> None:
    """An initially readable lookup cannot bypass the locked projection's own timestamps."""
    bot, client = _served_bot(tmp_path)
    _set_power(
        client,
        _ROOM,
        member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER, 2500)),
        encrypted=True,
    )
    principal = bot.journal_principal()
    prompt = await _pending_prompt_create(bot)

    async def observe_then_project(_room_id: str, _event_id: str) -> nio.RoomGetEventResponse:
        await principal.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=WriteStage.FINAL,
            event_id=_QUESTION,
            delivered_projections=(
                projection(
                    _QUESTION,
                    room_id=_ROOM,
                    thread_id=_THREAD,
                    sender=bot.matrix_id.full_id,
                    ts=2000,
                    content=prompt,
                ),
            ),
        )
        return _prompt_event(3000)

    client.room_get_event.side_effect = observe_then_project
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id=_QUESTION,
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult(
        "not_found",
    )
    client.room_get_event.assert_awaited_once_with(_ROOM, _QUESTION)
    assert not await principal.pending()
    client.room_send.assert_not_awaited()
    _set_power(client, _ROOM)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).selected_value == "circle"


async def test_new_prompt_is_pending_after_matrix_allocates_its_event_id(tmp_path: Path) -> None:
    """A successful send's exact ID is discoverable while its event is still being observed for projection."""
    bot, client = _served_bot(tmp_path)
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    prompt = interactive_prompt("Pick a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", prompt[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name

    async def observe(_delivery: MatrixDelivery, event_id: str) -> tuple[ProjectedEvent, ...]:
        assert (
            await answer_interactive_question(
                event_id,
                1,
                revision_event_id=event_id,
                acting_user_id="@outsider:localhost",
            )
        ).status == "not_found"
        assert (
            await answer_interactive_question(
                "$unrelated",
                1,
                revision_event_id="$unrelated",
                acting_user_id=_REQUESTER,
            )
        ).status == "not_found"
        client.room_get_state.assert_not_awaited()
        with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
            await answer_interactive_question(event_id, 1, revision_event_id=event_id, acting_user_id=_REQUESTER)
        client.room_send.assert_not_awaited()
        return (
            projection(
                event_id,
                room_id=_ROOM,
                thread_id=_THREAD,
                sender=bot.matrix_id.full_id,
                ts=3000,
                content=prompt,
            ),
        )

    worker = MatrixDeliveryWorker(store=principal, send=AsyncMock(return_value=_QUESTION), observe_delivered=observe)
    assert (
        await worker.deliver(
            delivery_id="$turn",
            stage=WriteStage.FINAL,
            room_id=_ROOM,
            thread_id=_THREAD,
            payload=prompt,
        )
        == _QUESTION
    )
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).selected_value == "circle"


@pytest.mark.parametrize(
    "membership",
    [
        joined_members_response(_ROOM, _REQUESTER),
        nio.JoinedMembersError("Not in this room", "M_FORBIDDEN", room_id=_ROOM, http_status=403),
        nio.JoinedMembersError("Unknown room", "M_NOT_FOUND", room_id=_ROOM, http_status=404),
    ],
    ids=["roster-without-bot", "forbidden", "room-not-found"],
)
async def test_prompt_is_not_found_when_its_bot_has_left(
    tmp_path: Path,
    membership: nio.JoinedMembersResponse | nio.JoinedMembersError,
) -> None:
    """A stale cache must not expose a question from a room the answering bot has left."""
    bot, client = await _served_prompt(tmp_path)
    client.joined_members.return_value = membership
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "not_found"
    client.room_get_state.assert_not_awaited()
    assert not await bot.journal_principal().pending()


async def test_uncached_room_is_not_found_for_a_running_bot(tmp_path: Path) -> None:
    """A running bot that no longer syncs the room must not disclose a prior prompt."""
    _, client = await _served_prompt(tmp_path)
    client.rooms = {}
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "not_found"
    client.joined_members.assert_not_awaited()


@pytest.mark.parametrize("unavailable", ["missing", "stopped", "draining", "no_client", "quiesced"])
async def test_unavailable_owner_does_not_disclose_private_prompts(
    tmp_path: Path,
    unavailable: str,
) -> None:
    """Until membership is verified, owner availability must not distinguish real and missing question IDs."""
    bot, client = await _served_prompt(tmp_path)
    match unavailable:
        case "missing":
            swap_fleet_bot(cast("ReadyRuntime", bot.orchestrator), bot.agent_name, None)
        case "stopped":
            bot.running = False
        case "draining":
            bot._runtime_view.phase = RunPhase.DRAINING
        case "no_client":
            bot.client = None
        case "quiesced":
            bot._runtime_view.ingestion_quiesced = True

    for requester in (_REQUESTER, "@former_member:localhost"):
        missing = await answer_interactive_question(
            "$missing",
            1,
            revision_event_id="$missing",
            acting_user_id=requester,
        )
        assert missing == InteractiveAnswerResult("not_found")
        assert (
            await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=requester)
            == missing
        )
    client.joined_members.assert_not_awaited()
    assert not await bot.journal_principal().pending()


async def test_api_drain_refuses_new_and_suspended_plugin_answers(tmp_path: Path) -> None:
    """Shutdown withdraws plugin admission without closing the general response gate."""
    bot, client = await _served_prompt(tmp_path)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    joined = client.joined_members.return_value

    async def begin_draining(_room_id: str) -> nio.JoinedMembersResponse:
        runtime.begin_shutdown()
        return joined

    client.joined_members.side_effect = begin_draining
    with pytest.raises(RuntimeError, match="Primary runtime stopped"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert runtime.running
    assert not runtime.response_admission_gate.closed
    with pytest.raises(RuntimeError, match="No live primary runtime"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("question_id", [_QUESTION, "$missing"])
async def test_runtime_stop_during_lookup_is_reported_regardless_of_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    question_id: str,
) -> None:
    """A primary runtime change is a retryable failure for both real and unknown prompts."""
    _, client = await _served_prompt(tmp_path)
    lookup = EventJournalStore.interactive_question_owner

    async def stop_after_lookup(store: EventJournalStore, question_event_id: str) -> QuestionOwner | None:
        owner = await lookup(store, question_event_id)
        bind_plugin_runtime(None)
        return owner

    monkeypatch.setattr(EventJournalStore, "interactive_question_owner", stop_after_lookup)
    with pytest.raises(RuntimeError, match="Primary runtime stopped"):
        await answer_interactive_question(question_id, 1, revision_event_id=question_id, acting_user_id=_REQUESTER)
    client.joined_members.assert_not_awaited()


@pytest.mark.parametrize("joined", [False, True])
async def test_session_change_is_only_disclosed_to_a_joined_requester(tmp_path: Path, joined: bool) -> None:
    """A session move during the room check is retryable only after the caller's membership was verified."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, *([_REQUESTER] if joined else []))
    await _prompt(bot)
    previous_roster = client.joined_members.return_value

    async def read_members(_room_id: str) -> nio.JoinedMembersResponse:
        bot.client = None
        return previous_roster

    client.joined_members.side_effect = read_members
    if joined:
        with pytest.raises(RuntimeError, match="changed sessions"):
            await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    else:
        assert await answer_interactive_question(
            _QUESTION,
            1,
            revision_event_id=_QUESTION,
            acting_user_id=_REQUESTER,
        ) == InteractiveAnswerResult(
            "not_found",
        )
    assert not await bot.journal_principal().pending()


async def test_membership_transport_failure_is_not_reported_as_not_found(tmp_path: Path) -> None:
    """A failed membership read cannot prove that either party has left."""
    bot, client = await _served_prompt(tmp_path)
    client.joined_members.return_value = nio.JoinedMembersError("Offline", "M_UNKNOWN", room_id=_ROOM, http_status=503)
    with pytest.raises(RuntimeError, match="room membership"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    client.joined_members.side_effect = OSError("Matrix unavailable")
    with pytest.raises(RuntimeError, match="room membership"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()


@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_contact_room_admits_parties_and_preserves_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a contact party can pick for the owner; replay reaches the runner under the contact send guard."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    bot = _contact_bot(config, paths)
    config.agents[bot.agent_name].access = ResponderAccessConfig(users=[CO_OWNER])
    client = _serve(bot, CONTACT_ROOM, OWNER, CO_OWNER, CAROL)
    _set_power(client, CONTACT_ROOM, levels={"events": {INTERACTIVE_ANSWER_EVENT_TYPE: 50}})
    await _prompt(bot, CONTACT_ROOM)
    with pytest.raises(InteractiveAnswerRefusedError, match="contact room"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=CAROL)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=OWNER)
    ).status == "answered"
    client.room_send.assert_not_awaited()
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    assert source.sender == OWNER
    assert source.source["contact_owner_id"] == source.source["run_requester_id"] == CO_OWNER

    guarded: list[bool] = []

    async def model(*_args: object, **_kwargs: object) -> str:
        guarded.append(send_refused(CONTACT_ROOM))
        return "The requester chose blue."

    runner = unwrap_extracted_collaborator(bot._response_runner)
    generated = AsyncMock(side_effect=model)
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(generated))
    await runner.handoff_runtime_source(source)
    await _drain_selections(bot)
    generated.assert_awaited_once()
    context: ResponseTurnContext = generated.await_args.args[0]
    assert guarded == [True]
    assert context.requester_id == CO_OWNER
    assert context.current_sender_id == OWNER
    assert context.reply_to_event_id == _QUESTION
    assert "blue" in context.prompt
    assert not await principal.is_pending(source.event_id)
    # The collected contact answer runs normally but has no real source event to receive an 👀.
    client.room_send.assert_not_awaited()


@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unresolved_grant_and_departure_never_claim_a_prompt(tmp_path: Path) -> None:
    """Reply membership remains an independent check; a leave during authorization takes the durable fence."""
    bot, client = await _served_prompt(tmp_path)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(current_room_members=True)
    with pytest.raises(ReplyMembershipPendingError):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    principal = bot.journal_principal()
    successful_state = client.room_get_state.return_value

    async def depart(room_id: str) -> nio.RoomGetStateResponse:
        await admit_room_membership(principal, room_id, "leave")
        return successful_state

    client.room_get_state.side_effect = depart
    with pytest.raises(RuntimeError, match="membership has ended"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not any(event.kind is EventKind.INTERACTIVE_ANSWER for event in await principal.pending())
    client.room_send.assert_not_awaited()


async def test_plugin_answer_validates_before_lookup(tmp_path: Path) -> None:
    """Reject tool calls, malformed values, and non-human identities even for an unknown question."""
    bot, _ = _served_bot(tmp_path)
    with (
        bind_current_tool_call(Mock(spec=ToolCall)),
        pytest.raises(RuntimeError, match=r"^answer_interactive_question\(\) cannot be called from a tool call$"),
    ):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    with pytest.raises(TypeError, match="option"):
        await answer_interactive_question(_QUESTION, True, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    with pytest.raises(ValueError, match="question_event_id"):
        await answer_interactive_question("\0", 1, revision_event_id="\0", acting_user_id=_REQUESTER)
    with pytest.raises(ValueError, match="revision_event_id"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id="\0", acting_user_id=_REQUESTER)
    with pytest.raises(ValueError, match="positive index"):
        await answer_interactive_question(_QUESTION, 0, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    with pytest.raises(InteractiveAnswerRefusedError, match="human"):
        await answer_interactive_question(
            _QUESTION,
            1,
            revision_event_id=_QUESTION,
            acting_user_id=bot.matrix_id.full_id,
        )
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "not_found"


@pytest.mark.parametrize("option", ["1", "blue", "🔵"])
async def test_option_rejects_strings_before_lookup(tmp_path: Path, option: str) -> None:
    """A numeric-looking string, stored value or emoji is not a button number."""
    await _served_prompt(tmp_path)
    with pytest.raises(TypeError, match="option"):
        await answer_interactive_question(
            _QUESTION,
            cast("int", option),
            revision_event_id=_QUESTION,
            acting_user_id=_REQUESTER,
        )


async def test_old_click_cannot_answer_a_replacement_that_reuses_yes(tmp_path: Path) -> None:
    """An edit can reuse a button key and value without reusing consent."""
    bot, client = _served_bot(tmp_path)
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    await principal.settle("$turn")
    original = interactive_prompt("Read the file?", "yes", source_event_id="$turn")
    replacement = interactive_edit(_QUESTION, "Change the file?", "yes", source_event_id="$turn")
    for event_id, ts, content in ((_QUESTION, 2000, original), ("$revision", 3000, replacement)):
        cast("dict[str, object]", content[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
        await admit(
            principal,
            event_id,
            room_id=_ROOM,
            thread_id=_THREAD,
            sender=bot.matrix_id.full_id,
            ts=ts,
            event_class=EventClass.CONTEXT_ONLY,
            content=content,
        )
    assert await _click(revision=_QUESTION) == InteractiveAnswerResult("not_found")
    assert not await principal.pending()
    client.room_send.assert_not_awaited()
    assert await _click(revision="$revision") == InteractiveAnswerResult("answered", "1", "Yes", "yes")
    assert await _click(99, revision=_QUESTION) == InteractiveAnswerResult("not_found")
    _assert_receipt(client, _REQUESTER, revision="$revision", key="1")
    (source,) = await principal.pending()
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    assert selection.question_text == "Change the file?"


@pytest.mark.parametrize("native_kind", [EventKind.REACTION, EventKind.MESSAGE], ids=["reaction", "typed-number"])
async def test_answer_waits_for_edit_and_contends_with_native_answer(tmp_path: Path, native_kind: EventKind) -> None:
    """Only the installed revision can be answered, and both entry points consume it once."""
    bot, client = await _served_prompt(tmp_path)
    principal = bot.journal_principal()
    edited = await _pending_prompt_edit(bot)
    assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
    with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
        await _click(revision="$revision")
    client.room_send.assert_not_awaited()
    await principal.acknowledge_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        event_id="$revision",
        delivered_projections=(
            projection(
                "$revision",
                room_id=_ROOM,
                thread_id=_THREAD,
                sender=bot.matrix_id.full_id,
                ts=3000,
                content=edited,
            ),
        ),
    )
    with pytest.raises(ValueError, match="current interactive question"):
        await _click(2, revision="$revision")
    reaction = native_kind is EventKind.REACTION
    await admit(
        principal,
        "$native-answer",
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=_REQUESTER,
        kind=native_kind,
        ts=4000,
        content=reaction_content(_QUESTION, "1") if reaction else {"msgtype": "m.text", "body": "1"},
    )
    assert await principal.stored_selection_revision("$native-answer") == "$revision"
    claim_native = principal.claim_interactive_reaction if reaction else principal.claim_interactive_text
    native, plugin = await asyncio.gather(
        claim_native(source_event_id="$native-answer"),
        _click(revision="$revision"),
    )
    if native is not None and native != "lost":
        assert native.selected_value == "circle"
        assert plugin.status == "already_answered"
        client.room_send.assert_not_awaited()
    else:
        assert plugin.status == "answered"
        assert plugin.selected_value == "circle"
        _assert_receipt(client, _REQUESTER, revision="$revision", key="1")


async def _admit_dispatch_input(
    principal: PrincipalStore,
    event_id: str,
    ts: int,
    content: dict[str, object],
    *,
    redacts: str | None = None,
) -> None:
    """Admit a full wire envelope so the journal dispatcher can replay it."""
    event, projected = message(
        event_id,
        room_id=_ROOM,
        sender=_REQUESTER,
        ts=ts,
        kind=EventKind.REDACTION if redacts is not None else EventKind.MESSAGE,
        content=content,
        redacts=redacts,
    )
    wire_type = "m.room.redaction" if redacts is not None else "m.room.message"
    source = event.source | {"type": wire_type, "sender": _REQUESTER, "origin_server_ts": ts}
    if redacts is not None:
        source["redacts"] = redacts
    await principal.admit(replace(event, source=source), projected)


@pytest.mark.parametrize("journey", ["control", "redact-question", "redact-edit", "approval-reply"])
async def test_digit_admitted_before_plugin_winner_does_not_dispatch_as_text(  # noqa: PLR0915 - one dispatch journey
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    journey: str,
) -> None:
    """The real ingress drains one answer and still sends unbound digits through ordinary ingress."""
    bot = _bot(tmp_path, journal_store=journal_store)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot, thread_id=None)
    principal = bot.journal_principal()
    revision = _QUESTION
    if journey == "redact-edit":
        revision = "$revision"
        edited = await _pending_prompt_edit(bot, thread_id=None)
        assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
        await principal.acknowledge_matrix_delivery(
            delivery_id="$edit",
            stage=WriteStage.FINAL,
            event_id=revision,
            delivered_projections=(
                projection(revision, room_id=_ROOM, sender=bot.matrix_id.full_id, ts=2500, content=edited),
            ),
        )

    digit: dict[str, object] = {"msgtype": "m.text", "body": "1"}
    approval_reply = journey == "approval-reply"
    bound = digit | {"m.relates_to": {"m.in_reply_to": {"event_id": "$card"}}} if approval_reply else digit
    await _admit_dispatch_input(principal, "$digit", 3000, bound)
    assert await principal.stored_selection_revision("$digit") == revision
    choice = 1 if journey == "redact-edit" else 2
    assert (await _click(choice, revision=revision)).status == "answered"
    _assert_receipt(client, _REQUESTER, revision=revision, key=str(choice))
    assert await principal.is_pending("$digit")
    assert await principal.stored_selection("$digit") is None
    assert await principal.stored_selection_revision("$digit") is None
    (synthetic,) = [event for event in await principal.pending() if event.kind is EventKind.INTERACTIVE_ANSWER]
    redact = journey.startswith("redact-")
    if redact:
        await _admit_dispatch_input(principal, "$redaction", 4000, {"redacts": revision}, redacts=revision)
        assert await principal.is_pending("$digit")
        assert await principal.stored_selection_revision(synthetic.event_id) is None

    approved: list[str] = []

    async def approval_effect(
        *,
        event: nio.RoomMessageText,
        before_consume: Callable[[], Awaitable[None]] | None,
        **_kwargs: object,
    ) -> bool:
        if event.event_id != "$digit":
            return False
        assert before_consume is not None
        await before_consume()
        assert bot._journal_dispatcher.semantic_consumer() is SemanticConsumer.APPROVAL_REPLY
        approved.append(event.body)
        return True

    if approval_reply:
        monkeypatch.setattr("mindroom.turns.ingress.maybe_handle_tool_approval_reply", approval_effect)

    runner = unwrap_extracted_collaborator(bot._response_runner)
    generated = AsyncMock(return_value=Unclaimed(UnclaimedReason.DECLINED))
    monkeypatch.setattr(runner, "generate_response", generated)
    for _ in range(2):
        await bot._journal_dispatcher.drain_once()
        await _drain_selections(bot)
    requests: list[ResponseRequest] = [call.args[0] for call in generated.await_args_list]
    assert [(request.response_envelope.body, request.interactive_prompt_source_event_id) for request in requests] == (
        [] if redact else [("The user selected: red", "$turn")]
    )
    assert approved == (["1"] if approval_reply else [])
    assert await principal.is_settled("$digit")
    assert await principal.is_settled(synthetic.event_id)
    assert not await principal.pending()
    sent_types = [call.kwargs.get("message_type") for call in client.room_send.await_args_list]
    assert sent_types.count(INTERACTIVE_ANSWER_EVENT_TYPE) == 1
    receipt = await principal.load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id(revision),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert receipt.acknowledged_event_id is not None
    await _admit_dispatch_input(principal, "$unbound", 5000, digit)
    await bot._journal_dispatcher.drain_once()
    await _drain_selections(bot)
    assert [call.args[0].response_envelope.body for call in generated.await_args_list[len(requests) :]] == ["1"]


async def test_departure_settles_an_answer_committed_before_dispatch(tmp_path: Path) -> None:
    """A synthetic answer cannot resume under a later room membership."""
    bot, client = _served_bot(tmp_path)
    principal = bot.journal_principal()
    await admit_room_membership(principal, _ROOM, "join")
    await _prompt(bot)
    client.room_send.side_effect = OSError("Matrix unavailable")
    assert (
        await answer_interactive_question(_QUESTION, 2, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    client.room_send.assert_awaited_once()
    (source,) = await principal.pending()
    await admit_room_membership(principal, _ROOM, "leave")
    await admit_room_membership(principal, _ROOM, "join")
    assert not await principal.is_pending(source.event_id)


async def test_plugin_answer_flushes_earlier_debounced_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK answer uses the same requester barrier as a native selection."""
    bot, client = await _served_prompt(tmp_path)
    room = client.rooms[_ROOM]
    runner = unwrap_extracted_collaborator(bot._response_runner)
    gate = bot._coalescing_gate
    dispatched: list[str] = []
    earlier_dispatched = asyncio.Event()

    async def dispatch(turn: PreparedTurn) -> None:
        if turn.selection is None:
            dispatched.append("earlier")
            earlier_dispatched.set()
        else:
            assert await bot._interactive_selections.dispatch_selection_turn(turn)

    async def answer(_request: ResponseRequest) -> Unclaimed:
        dispatched.append("answer")
        return Unclaimed(UnclaimedReason.DECLINED)

    monkeypatch.setattr(gate, "_dispatch_turn", dispatch)
    monkeypatch.setattr(runner, "generate_response", answer)
    ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, _REQUESTER)
    target = bot._conversation_resolver.build_message_target(
        room_id=_ROOM,
        thread_id=_THREAD,
        reply_to_event_id="$earlier",
    )
    ticket.admit(
        requester_coalescing_key(_ROOM, target.lifecycle_key.thread_id, _REQUESTER),
        PendingEvent(
            room=room,
            event=PreparedIngress(sender=_REQUESTER, event_id="$earlier", body="Earlier", source={}),
            facts=_requester_facts(),
            text_debounce_seconds=20.0,
        ),
    )
    await asyncio.sleep(0)
    assert not earlier_dispatched.is_set()
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    await bot._journal_dispatcher.drain_once()
    # Do not force-drain the gate: the new barrier itself must release the debounce.
    async with asyncio.timeout(3):
        await earlier_dispatched.wait()
        await _drain_selections(bot)
    assert dispatched == ["earlier", "answer"]


async def test_question_in_plugin_answer_reply_uses_real_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The follow-up's delivered content projects another answerable prompt on the original Matrix anchor."""
    bot, client = await _served_prompt(tmp_path)
    sent: dict[str, dict[str, object]] = {}

    def send(*, room_id: str, content: dict[str, object], **_kwargs: object) -> nio.RoomSendResponse:
        event_id = f"$out-{len(sent)}"
        sent[event_id] = content
        return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

    def observe(_room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        result = _make_room_get_event_response(event_id, sender=bot.matrix_id.full_id)
        if event_id in sent:
            result.event.source["content"] = sent[event_id]
            result.event.server_timestamp = 3000 + int(event_id.removeprefix("$out-"))
        return result

    client.room_send.side_effect = send
    client.room_get_event.side_effect = observe
    model = AsyncMock(
        return_value="Choose a shape.\n\n```interactive\n"
        '{"question":"Pick a shape", "options":[{"label":"Circle","value":"circle"}]}\n```',
    )
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    await bot._journal_dispatcher.drain_once()
    await _drain_selections(bot)
    model.assert_awaited_once()
    ((revision_event_id, prompt),) = (
        (event_id, content) for event_id, content in sent.items() if INTERACTIVE_PROMPT_KEY in content
    )
    assert prompt[INTERACTIVE_PROMPT_KEY]["source_event_id"] == "$turn"
    question = prompt["m.relates_to"]["event_id"]
    owner = await bot.orchestrator.event_journal_store().interactive_question_owner(question)
    assert owner is not None
    assert (owner.principal_id, owner.room_id) == (bot.journal_principal().principal_id, _ROOM)
    assert owner.created_ts is not None
    assert owner.revision_ts is not None
    assert (
        await answer_interactive_question(question, 1, revision_event_id=revision_event_id, acting_user_id=_REQUESTER)
    ).selected_value == "circle"


async def _project_sdk_prompt(
    bot: AgentBot,
    *,
    edited: bool = False,
    unresolved: bool = False,
    options: dict[str, str] | None = None,
    thread_id: str | None = _THREAD,
) -> dict[str, object]:
    principal = bot.journal_principal()
    if edited:
        await _prompt(bot, thread_id=thread_id)
        content = interactive_edit(_QUESTION, "Pick a shape", "circle", source_event_id="$turn")
        if unresolved:
            content = sidecar(content)
    else:
        await admit(principal, "$turn", room_id=_ROOM, thread_id=thread_id, sender=_REQUESTER)
        await principal.settle("$turn")
        content = interactive_prompt("Pick a shape", "circle", source_event_id="$turn")
        if unresolved:
            content["io.mindroom.long_text"] = {"version": 2, "encoding": "matrix_event_content_json"}
            content["url"] = "mxc://example.org/body"
    metadata = cast("dict[str, object]", content[INTERACTIVE_PROMPT_KEY])
    metadata["creator_agent"] = bot.agent_name
    if options is not None:
        metadata["options"] = options
        metadata["option_labels"] = options
    await admit(
        principal,
        "$revision" if edited else _QUESTION,
        room_id=_ROOM,
        thread_id=thread_id,
        sender=bot.matrix_id.full_id,
        ts=3000,
        event_class=EventClass.CONTEXT_ONLY,
        content=content,
    )
    return content


@pytest.mark.parametrize("edited", [False, True], ids=["original", "edit"])
async def test_unresolved_sidecar_prompt_can_be_answered(tmp_path: Path, edited: bool) -> None:
    """Sidecar hydration is not a prerequisite for replaying the prompt with its original Matrix anchor."""
    bot, _ = _served_bot(tmp_path)
    await _project_sdk_prompt(bot, edited=edited, unresolved=True)
    store = bot.orchestrator.event_journal_store()
    visible = await store.backend.read(
        lambda tx: tx.fetchone("SELECT content_json FROM visible_messages WHERE logical_event_id = ?", (_QUESTION,)),
    )
    assert visible is not None
    assert visible["content_json"] is None
    result = await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id="$revision" if edited else _QUESTION,
        acting_user_id=_REQUESTER,
    )
    assert result.status == "answered"
    assert result.selected_value == "circle"
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    assert source.source["prompt_source_event_id"] == "$turn"
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    assert (selection.question_event_id, selection.question_text, selection.selected_value) == (
        _QUESTION,
        "Pick a shape",
        "circle",
    )


@pytest.mark.parametrize("unresolved", [False, True], ids=["inline", "sidecar"])
async def test_answer_of_legacy_projected_prompt(tmp_path: Path, unresolved: bool) -> None:
    """Old projections still register, and anchor to the logical question if the old body is unresolved."""
    bot, _ = _served_bot(tmp_path)
    content = await _project_sdk_prompt(bot, unresolved=unresolved)
    store = bot.orchestrator.event_journal_store()
    await store.backend.write(
        lambda tx: tx.execute(
            "UPDATE interactive_questions SET question_json = json_remove(question_json, '$.source_event_id')",
        ),
    )
    principal = bot.journal_principal()
    prompt = interactive_prompt_from_content(content)
    assert prompt is not None
    assert await principal.interactive_prompt_is_current(room_id=_ROOM, question_event_id=_QUESTION, expected=prompt)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    (source,) = await principal.pending()
    assert source.source["prompt_source_event_id"] == (_QUESTION if unresolved else "$turn")


@pytest.mark.parametrize("old", ["question", "anchor"])
async def test_old_epoch_prompt_is_not_found(tmp_path: Path, old: str) -> None:
    """Old projected history is not retryable, whether the stale epoch belongs to the prompt or its source."""
    bot, client = _served_bot(tmp_path)
    await _project_sdk_prompt(bot, unresolved=True)
    store = bot.orchestrator.event_journal_store()
    # Keep the projection as stale history while simulating a membership epoch advance.
    await store.backend.write(lambda tx: tx.execute("UPDATE room_membership SET membership_epoch = 1"))
    if old == "anchor":
        await store.backend.write(lambda tx: tx.execute("UPDATE visible_messages SET membership_epoch = 1"))
    assert await store.interactive_question_owner(_QUESTION) is not None
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id=_QUESTION,
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult(
        "not_found",
    )
    client.room_send.assert_not_awaited()
    assert not await bot.journal_principal().pending()


async def test_button_index_uses_only_its_explicit_numbered_key(tmp_path: Path) -> None:
    """Button numbers address aliases, not values or insertion positions."""
    bot, _ = _served_bot(tmp_path)
    # Neither iteration position nor the option whose value equals the index gets picked.
    await _project_sdk_prompt(bot, options={"🟢": "3", "2": "1", "1": "blue"})
    with pytest.raises(ValueError, match="current interactive question"):
        await answer_interactive_question(_QUESTION, 3, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    answer = await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert (answer.status, answer.selected_key, answer.selected_value) == ("answered", "1", "blue")


def _prompt_redaction(target: str) -> nio.Event:
    event = nio.Event.parse_event(
        {
            "event_id": "$redaction",
            "sender": _REQUESTER,
            "origin_server_ts": 4000,
            "type": "m.room.redaction",
            "redacts": target,
            "content": {},
        },
    )
    assert isinstance(event, nio.Event)
    return event


@pytest.mark.parametrize(
    ("redacted", "repair_available"),
    [(_QUESTION, True), ("$revision", True), (_QUESTION, False), ("$revision", False), (None, True)],
)
async def test_plugin_answer_repairs_sync_gap_before_claiming(
    tmp_path: Path,
    redacted: str | None,
    repair_available: bool,
) -> None:
    """A repairable gap must be walked before the surviving prompt can be answered."""
    bot, client = _served_bot(tmp_path)
    await _project_sdk_prompt(bot, edited=redacted == "$revision")
    principal = bot.journal_principal()
    assert await record_room_history_recovery(principal, _ROOM) is not None
    events = [] if redacted is None else [_prompt_redaction(redacted)]

    async def page(*_args: object, **_kwargs: object) -> nio.RoomMessagesResponse:
        assert bot.orchestrator.response_admission_gate.in_flight_response_count == 0
        if not repair_available:
            msg = "Raw Matrix transport detail"
            raise OSError(msg)
        return nio.RoomMessagesResponse(_ROOM, events, "start", None)

    client.room_messages.side_effect = page
    if not repair_available:
        with pytest.raises(RuntimeError, match="history recovery") as raised:
            await answer_interactive_question(
                _QUESTION,
                1,
                revision_event_id="$revision" if redacted == "$revision" else _QUESTION,
                acting_user_id=_REQUESTER,
            )
        assert "Raw Matrix transport detail" not in str(raised.value)
    else:
        answer = await answer_interactive_question(
            _QUESTION,
            1,
            revision_event_id="$revision" if redacted == "$revision" else _QUESTION,
            acting_user_id=_REQUESTER,
        )
        assert await principal.room_history_recovery(_ROOM) is None
        if redacted is None:
            assert answer.selected_value == "circle"
            client.room_send.assert_awaited_once()
        else:
            assert answer == InteractiveAnswerResult("not_found")
    if redacted is not None:
        assert not await principal.pending()
        client.room_send.assert_not_awaited()
    client.room_messages.assert_awaited_once()


async def test_answer_rechecks_requester_after_paging_room_history(tmp_path: Path) -> None:
    """Losing room access during pagination cannot leave a usable approval to answer."""
    bot, client = await _served_prompt(tmp_path)
    principal = bot.journal_principal()
    assert await record_room_history_recovery(principal, _ROOM) is not None

    async def page(*_args: object, **_kwargs: object) -> nio.RoomMessagesResponse:
        client.joined_members.return_value = joined_members_response(_ROOM, bot.matrix_id.full_id)
        return nio.RoomMessagesResponse(_ROOM, [], "start", None)

    client.room_messages.side_effect = page
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id=_QUESTION,
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult(
        "not_found",
    )
    client.room_messages.assert_awaited_once()
    client.room_send.assert_not_awaited()
    assert not await principal.pending()


async def test_winning_receipt_recovers_without_replaying_or_settling_the_answer(tmp_path: Path) -> None:
    """A lost send retries the exact receipt without touching the pending answer turn."""
    bot, client = await _served_prompt(tmp_path)
    client.room_send.side_effect = OSError("Matrix response lost")
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    first_send = client.room_send.await_args.kwargs
    client.room_send.side_effect = None
    client.room_send.return_value = nio.RoomSendResponse("$receipt", _ROOM)
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    assert (await gateway.recover_deliveries()).recovered == 1
    assert client.room_send.await_args.kwargs == first_send
    assert first_send["message_type"] == "io.mindroom.interactive_answer"
    assert (
        await answer_interactive_question(_QUESTION, 2, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "already_answered"
    assert (await gateway.recover_deliveries()).recovered == 0
    assert client.room_send.await_count == 2
    client.room_get_event.assert_not_awaited()
    client.room_messages.assert_not_awaited()
    (source,) = await bot.journal_principal().pending()
    assert source.kind is EventKind.INTERACTIVE_ANSWER


@pytest.mark.parametrize("initially_encrypted", [True, False], ids=["encryption-floor", "encryption-upgrade"])
async def test_receipt_encryption_deferral_survives_device_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initially_encrypted: bool,
) -> None:
    """No PUT on a stale plaintext cache means a new device can still make the first attempt."""
    bot, client = await _served_prompt(tmp_path)
    _set_power(client, _ROOM, encrypted=initially_encrypted)
    if not initially_encrypted:
        client.room_get_state_event.return_value = nio.RoomGetStateEventError("Offline", http_status=503)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    _set_power(client, _ROOM, encrypted=True)
    assert (await gateway.recover_deliveries()).recovered == 0
    client.room_send.assert_not_awaited()

    bot._sending_device_id = "new-device"
    client.rooms[_ROOM].encrypted = True
    client.olm = Mock()
    monkeypatch.setattr(crypto, "ENCRYPTION_ENABLED", True)
    assert (await gateway.recover_deliveries()).recovered == 1
    client.room_messages.assert_not_awaited()
    _assert_receipt(client, _REQUESTER, revision=_QUESTION, key="1")
    receipt = await bot.journal_principal().load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id(_QUESTION),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert receipt.result == {"require_encryption": True}


async def test_receipt_reconciles_when_encryption_changes_the_transaction_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ambiguous plaintext attempt must not be repeated as a new encrypted event on the same device."""
    bot, client = await _served_prompt(tmp_path)
    client.room_send.side_effect = OSError("Matrix accepted the receipt but its reply was lost")
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"
    _assert_receipt(client, _REQUESTER, revision=_QUESTION, key="1")
    accepted = nio.UnknownEvent(
        {
            "type": INTERACTIVE_ANSWER_EVENT_TYPE,
            "event_id": "$accepted",
            "sender": bot.matrix_id.full_id,
            "origin_server_ts": 4000,
            "content": client.room_send.await_args.kwargs["content"],
        },
        INTERACTIVE_ANSWER_EVENT_TYPE,
    )
    client.room_send.side_effect = None
    client.room_send.return_value = nio.RoomSendResponse("$duplicate", _ROOM)
    _set_power(client, _ROOM, encrypted=True)
    client.rooms[_ROOM].encrypted = True
    client.olm = Mock()
    monkeypatch.setattr(crypto, "ENCRYPTION_ENABLED", True)

    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [], "start", None)
    outcome = await gateway.recover_deliveries()
    client.room_send.assert_awaited_once()
    assert outcome.failed == 1

    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [accepted], "start", None)
    assert (await gateway.recover_deliveries()).recovered == 1
    client.room_send.assert_awaited_once()
    receipt = await bot.journal_principal().load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id(_QUESTION),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert receipt.acknowledged_event_id == "$accepted"


@pytest.mark.parametrize("block", ["first-sync", "unreadable"])
async def test_plugin_answer_does_not_consume_without_complete_room_history(tmp_path: Path, block: str) -> None:
    """Unfinished history fails closed; a hidden question cannot reveal or trigger a repair."""
    bot, client = _newcomer_room(tmp_path, events_default=0, encrypted=False, history="joined")
    await _prompt(bot)
    principal = bot.journal_principal()
    recovery = await record_room_history_recovery(principal, _ROOM)
    assert recovery is not None
    if block == "unreadable":
        assert await answer_interactive_question(
            _QUESTION,
            1,
            revision_event_id=_QUESTION,
            acting_user_id=_NEWCOMER,
        ) == InteractiveAnswerResult(
            "not_found",
        )
    else:
        bot._first_sync_done = False
        with pytest.raises(RuntimeError, match="first sync"):
            await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await principal.pending()
    client.room_send.assert_not_awaited()
    client.room_messages.assert_not_awaited()


async def test_plugin_answer_retries_when_a_sync_gap_arrives_before_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new repairable gap fences the claim even after the preflight repair check."""
    bot, client = await _served_prompt(tmp_path)
    principal = bot.journal_principal()
    hydrator = bot.conversation_reader.hydrator
    repair = hydrator.repair_room_history

    async def repair_then_record_gap(room_id: str) -> bool:
        repaired = await repair(room_id)
        assert await record_room_history_recovery(principal, room_id) is not None
        return repaired

    with monkeypatch.context() as patch:
        patch.setattr(hydrator, "repair_room_history", repair_then_record_gap)
        with pytest.raises(RuntimeError, match=r"^Interactive question room history recovery is pending$"):
            await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await principal.pending()
    client.room_send.assert_not_awaited()
    client.room_messages.assert_not_awaited()

    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [], "start", None)
    answer = await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert (answer.status, answer.selected_value) == ("answered", "blue")
    assert await principal.room_history_recovery(_ROOM) is None
    client.room_messages.assert_awaited_once()
    _assert_receipt(client, _REQUESTER, revision=_QUESTION, key="1")


def _prompt_point_read(
    bot: AgentBot,
    event_id: str,
    *,
    content: dict[str, object],
    redacted: bool = False,
) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
    """The room event API returns a stripped event with a redaction marker, not a timeline redaction."""
    return nio.RoomGetEventResponse.from_dict(
        {
            "event_id": event_id,
            "room_id": _ROOM,
            "type": "m.room.message",
            "sender": bot.matrix_id.full_id,
            "origin_server_ts": 3000,
            "content": {} if redacted else {"msgtype": "m.text", "body": "Pick a shape", **content},
            "unsigned": {"redacted_because": _prompt_redaction(event_id).source} if redacted else {},
        },
    )


async def _exhaust_answer_gap(bot: AgentBot, client: AsyncMock) -> None:
    principal = bot.journal_principal()
    assert await record_room_history_recovery(principal, _ROOM) is not None
    hydrator = bot.conversation_reader.hydrator
    hydrator.max_requests = 1
    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [], "start", "more")
    await hydrator.repair_room_history(_ROOM)
    recovery = await principal.room_history_recovery(_ROOM)
    assert recovery is not None
    assert recovery.state is HistoryRecoveryState.TRUNCATED


@_redaction_targets
async def test_truncated_gap_requires_an_intact_question_and_revision(tmp_path: Path, target: str) -> None:
    """A redaction off the paginated page wins over the still-readable local projection."""
    bot, client = _served_bot(tmp_path)
    edit = await _project_sdk_prompt(bot, edited=True)
    await _exhaust_answer_gap(bot, client)
    client.room_get_event.side_effect = lambda _, eid: _prompt_point_read(
        bot,
        eid,
        content=edit if eid == "$revision" else {},
        redacted=eid == target,
    )
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id="$revision",
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult("not_found")
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("history", ["truncated", "unobserved-sliding-room"])
async def test_exact_prompt_proof_rechecks_access_and_does_not_fetch_unknown_revisions(
    tmp_path: Path,
    history: str,
) -> None:
    """A point-read roundtrip does not authorize a requester who left during it."""
    bot, client = await _served_prompt(tmp_path)
    if history == "truncated":
        await _exhaust_answer_gap(bot, client)
    else:
        # A first frame for another room can leave this room in the restored nio cache.
        bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
        assert bot.first_sync_complete
        assert _ROOM in client.rooms
        assert await bot.journal_principal().room_history_recovery(_ROOM) is None
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id="$wrong",
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult("not_found")
    client.room_get_event.assert_not_awaited()

    async def read_event(_room_id: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        client.joined_members.return_value = joined_members_response(_ROOM, bot.matrix_id.full_id)
        return _prompt_point_read(bot, event_id, content={})

    client.room_get_event.side_effect = read_event
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id=_QUESTION,
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult("not_found")
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("new_gap", [False, True], ids=["transport", "superseded-proof"])
async def test_truncated_prompt_proof_failure_is_retryable(tmp_path: Path, new_gap: bool) -> None:
    """Transport failure and a superseded gap cannot authorize the pending claim."""
    bot, client = await _served_prompt(tmp_path)
    await _exhaust_answer_gap(bot, client)
    principal = bot.journal_principal()

    async def read_event(_room_id: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        if new_gap:
            await _exhaust_answer_gap(bot, client)
            return _prompt_point_read(bot, event_id, content={})
        msg = "Raw Matrix transport failure"
        raise OSError(msg)

    client.room_get_event.side_effect = read_event
    error = "history recovery is pending" if new_gap else "Unable to verify interactive question events"
    with pytest.raises(RuntimeError, match=error):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await principal.pending()
    client.room_send.assert_not_awaited()


async def test_plugin_answer_allows_old_and_new_prompts_after_truncated_recovery(tmp_path: Path) -> None:
    """Spending the room repair budget does not permanently fence interactive answers."""
    bot, client = await _served_prompt(tmp_path)
    principal = bot.journal_principal()
    await _exhaust_answer_gap(bot, client)
    recovery = await principal.room_history_recovery(_ROOM)

    new_source = "$new-turn"
    new_question, new_revision = "$new-question", "$new-revision"
    await admit(principal, new_source, room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER, ts=60_000)
    await principal.settle(new_source)
    await admit(
        principal,
        new_question,
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=bot.matrix_id.full_id,
        ts=61_000,
        event_class=EventClass.CONTEXT_ONLY,
        content={"msgtype": "m.text", "body": "Thinking..."},
    )
    content = interactive_edit(new_question, "Pick a shape", "circle", source_event_id=new_source)
    cast("dict[str, object]", content[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await admit(
        principal,
        new_revision,
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=bot.matrix_id.full_id,
        ts=62_000,
        event_class=EventClass.CONTEXT_ONLY,
        content=content,
    )
    original = interactive_prompt("Pick a shape", "blue", source_event_id="$turn")
    client.room_get_event.side_effect = lambda _, eid: _prompt_point_read(
        bot,
        eid,
        content={_QUESTION: original, new_question: {}, new_revision: content}[eid],
    )
    surviving = await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert (surviving.status, surviving.selected_value) == ("answered", "blue")
    new = await answer_interactive_question(new_question, 1, revision_event_id=new_revision, acting_user_id=_REQUESTER)
    assert (new.status, new.selected_value) == ("answered", "circle")
    assert client.room_send.await_count == 2
    assert await principal.room_history_recovery(_ROOM) == recovery
    client.room_messages.assert_awaited_once()


@pytest.mark.parametrize("changed", ["first sync", "configuration"])
async def test_plugin_answer_rechecks_authorization_after_repair(tmp_path: Path, changed: str) -> None:
    """Repair releases admission, so a runtime change during pagination must force a retry."""
    bot, client = await _served_prompt(tmp_path)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    principal = bot.journal_principal()
    assert await record_room_history_recovery(principal, _ROOM) is not None

    async def page(*_args: object, **_kwargs: object) -> nio.RoomMessagesResponse:
        if changed == "first sync":
            bot._first_sync_done = False
        else:
            runtime.config = runtime.config.model_copy(deep=True)
        return nio.RoomMessagesResponse(_ROOM, [], "start", None)

    client.room_messages.side_effect = page
    with pytest.raises(RuntimeError, match=changed):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert await principal.room_history_recovery(_ROOM) is None
    assert not await principal.pending()
    client.room_send.assert_not_awaited()


async def _answered_edit(bot: AgentBot, *, thread_id: str | None = _THREAD) -> JournalEvent:
    """Claim the edited prompt without draining its pending answer."""
    await _project_sdk_prompt(bot, edited=True, thread_id=thread_id)
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id="$revision", acting_user_id=_REQUESTER)
    ).status == "answered"
    (source,) = await bot.journal_principal().pending()
    return source


async def test_receipt_proof_failure_defers_first_attempt_across_device_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gap after the answer commits must not invent an attempted send on the old device."""
    bot, client = _served_bot(tmp_path)
    principal = bot.journal_principal()
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    bot.conversation_reader.hydrator.max_requests = 1
    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [], "start", "more")
    client.room_get_event.side_effect = OSError("Cannot verify the prompt yet")

    async def gap_then_flush(revision_id: str) -> None:
        assert await record_room_history_recovery(principal, _ROOM) is not None
        await gateway.flush_interactive_answer_receipt(revision_id)

    monkeypatch.setattr(bot, "flush_interactive_answer_receipt", gap_then_flush)
    source = await _answered_edit(bot)
    assert (await gateway.recover_deliveries()).failed == 1
    client.room_send.assert_not_awaited()
    client.room_messages.assert_awaited_once()
    receipt = await principal.load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id("$revision"),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert not receipt.resolved
    assert not receipt.attempted
    assert receipt.sending_device_id is None

    bot._sending_device_id = "new-device"
    edit = interactive_edit(_QUESTION, "Pick a shape", "circle", source_event_id="$turn")
    client.room_get_event.side_effect = lambda _, eid: _prompt_point_read(
        bot,
        eid,
        content=edit if eid == "$revision" else {},
    )
    outcome = await gateway.recover_deliveries()
    assert outcome.complete
    assert outcome.recovered == 1
    client.room_messages.assert_awaited_once()  # No device reconciliation for an unattempted receipt.
    _assert_receipt(client, _REQUESTER, revision="$revision", key="1")
    assert await principal.is_pending(source.event_id)


@_redaction_targets
@pytest.mark.parametrize("retry", [False, True], ids=["first-send", "retry"])
async def test_known_prompt_redaction_retires_an_unpublished_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    retry: bool,
) -> None:
    """Another managed observer can stop both immediate and recovered publication."""
    bot, client = _served_bot(tmp_path)
    observer = bot.orchestrator.event_journal_store().principal("observer")
    flush = bot.flush_interactive_answer_receipt

    async def record_redaction() -> None:
        await admit(observer, "$redaction", room_id=_ROOM, kind=EventKind.REDACTION, redacts=target)

    async def redact_then_flush(revision_id: str) -> None:
        await record_redaction()
        await flush(revision_id)

    if retry:
        client.room_send.side_effect = OSError("Matrix response lost")
    else:
        monkeypatch.setattr(bot, "flush_interactive_answer_receipt", redact_then_flush)
    source = await _answered_edit(bot)
    if retry:
        client.room_send.assert_awaited_once()
        client.room_send.side_effect = None
        client.room_send.reset_mock()
        await record_redaction()

    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    recovered = await gateway.recover_deliveries()
    client.room_send.assert_not_awaited()
    assert recovered.recovered == 0
    assert not recovered.unsent
    principal = bot.journal_principal()
    receipt = await principal.load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id("$revision"),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert receipt.retired
    assert receipt.acknowledged_event_id is None
    assert await principal.stored_selection(source.event_id) is not None


async def _redact_sdk_prompt(bot: AgentBot, target: str) -> None:
    await admit(
        bot.journal_principal(),
        "$redaction",
        room_id=_ROOM,
        sender=_REQUESTER,
        ts=4000,
        kind=EventKind.REDACTION,
        redacts=target,
    )


async def _assert_scrubbed_answer(bot: AgentBot, event_id: str) -> None:
    principal = bot.journal_principal()
    assert not await principal.is_pending(event_id)
    assert await principal.stored_selection(event_id) is None
    store = bot.orchestrator.event_journal_store()
    row = await store.backend.read(
        lambda tx: tx.fetchone("SELECT state, source_json FROM journal_events WHERE event_id = ?", (event_id,)),
    )
    assert row is not None
    assert (row["state"], row["source_json"]) == ("settled", "")


@_redaction_targets
async def test_redacted_prompt_cannot_replay_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Redaction discards the selected revision, and replay settles the pending answer without it."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    bot = _bot(tmp_path, journal_store=store)
    _serve(bot, _ROOM, _REQUESTER)
    source = await _answered_edit(bot)
    await _redact_sdk_prompt(bot, target)
    try:
        principal = bot.journal_principal()
        assert await principal.stored_selection(source.event_id) is None
        assert await principal.is_pending(source.event_id)
    finally:
        await store.close()

    reopened = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        client = _serve(restarted, _ROOM, _REQUESTER)
        model = AsyncMock(return_value="should not run")
        monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
        runner = unwrap_extracted_collaborator(restarted._response_runner)
        await restarted._journal_dispatcher.drain_once()
        await _assert_scrubbed_answer(restarted, source.event_id)
        # A replay that read the source just before redaction must be harmless too.
        await runner.handoff_runtime_source(source)
        await _drain_selections(restarted)
        await _assert_scrubbed_answer(restarted, source.event_id)
        model.assert_not_awaited()
        client.room_send.assert_not_awaited()
    finally:
        await reopened.close()


@_redaction_targets
async def test_redaction_racing_turn_record_ends_plugin_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Even an in-flight selection stops without retry when the revision or logical question is redacted."""
    bot, client = _served_bot(tmp_path)
    source = await _answered_edit(bot)
    client.room_send.reset_mock()
    model = AsyncMock(return_value="should not run")
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
    selections = bot._interactive_selections
    record_turn = selections.deps.turn_store.record_pending_turn

    async def redact_then_record(record: TurnRecord) -> PendingTurn | None:
        await _redact_sdk_prompt(bot, target)
        result = await record_turn(record)
        assert result is not None
        assert bool(result.deleted_sources) is (target == _QUESTION)
        return result

    monkeypatch.setattr(selections.deps.turn_store, "record_pending_turn", redact_then_record)
    settle = AsyncMock(wraps=selections.deps.settle_dispatch_sources)
    monkeypatch.setattr(selections, "deps", replace(selections.deps, settle_dispatch_sources=settle))
    await bot._journal_dispatcher.drain_once()
    await _drain_selections(bot)
    settle.assert_awaited_once_with((source.event_id,))
    await _assert_scrubbed_answer(bot, source.event_id)
    model.assert_not_awaited()
    client.room_send.assert_not_awaited()


def _answer_sources(source_event_id: str) -> ResponseSources:
    return ResponseSources((source_event_id,), (source_event_id,), (_QUESTION,))


async def _start_plugin_answer_reply(
    bot: AgentBot,
    client: AsyncMock,
    *,
    thread_id: str | None = _THREAD,
) -> tuple[str, str, str]:
    """Start a plugin answer's reply with a pending source, confirmed placeholder, and open span."""
    source = await _answered_edit(bot, thread_id=thread_id)
    principal = bot.journal_principal()
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    selections = bot._interactive_selections
    response_target = selections._interactive_selection_target(_ROOM, selection)
    record = selections._selection_turn_record(
        selection,
        facts=_requester_facts(),
        source_event_id=source.event_id,
        response_target=response_target,
    )
    placeholder, span_id = await bot._visible_responses.deliver_selection_acknowledgement(
        record,
        target=response_target,
        response_text="Thinking...",
        delivery_turn_id=source.event_id,
        ai_run_content={},
    )
    assert placeholder is not None
    assert span_id is not None
    assert client.room_send.await_args.kwargs["content"]["body"] == "Thinking..."
    ack = await principal.load_matrix_delivery(delivery_id=source.event_id, stage=WriteStage.INITIAL)
    assert ack is not None
    assert ack.acknowledged_event_id == placeholder
    await bot._reply_runtime.claim(
        sources=ResponseSources(
            pending_event_ids=(source.event_id,),
            logical_source_event_ids=record.source_event_ids,
            discovery_event_ids=record.discovery_event_ids,
        ),
        room_id=_ROOM,
        thread_id=thread_id,
        existing_event_id=placeholder,
        interactive_span_id=span_id,
    )
    reply = await principal.replies.for_event(placeholder)
    assert reply is not None
    assert (reply.state, reply.current_span_id) == (ReplyState.ACTIVE, span_id)
    return source.event_id, placeholder, reply.reply_id


@_redaction_targets
async def test_first_sync_redaction_ends_a_plugin_reply_waiting_for_restart_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """A takeover before sync must not strand an acknowledged Thinking reply when sync deletes its prompt."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    try:
        bot = _bot(tmp_path, journal_store=store)
        client = _serve(bot, _ROOM, _REQUESTER)
        source_event_id, placeholder, reply_id = await _start_plugin_answer_reply(bot, client)
    finally:
        await store.close()

    reopened = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        client = _serve(restarted, _ROOM, _REQUESTER)
        client.room_redact.return_value = nio.RoomRedactResponse(event_id="$remove-placeholder", room_id=_ROOM)
        await restarted._take_over_replies()
        principal = restarted.journal_principal()
        waiting = await principal.replies.load(reply_id)
        assert waiting is not None
        assert (waiting.state, waiting.current_span_id) == (ReplyState.ACTIVE, None)
        assert await principal.is_pending(source_event_id)

        await _redact_sdk_prompt(restarted, target)
        assert await principal.stored_selection(source_event_id) is None
        assert await principal.is_pending(source_event_id)

        model = AsyncMock(return_value="deleted prompt should not run")
        monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
        await restarted._journal_dispatcher.drain_once()
        await _drain_selections(restarted)
        assert await wait_for_background_tasks(timeout=5, owner=restarted._runtime_view)
        await _assert_scrubbed_answer(restarted, source_event_id)
        client.room_redact.assert_awaited_once_with(_ROOM, placeholder, reason="Reply removed")
        cleaned = await principal.replies.load(reply_id)
        assert cleaned is not None
        assert (cleaned.state, cleaned.redaction_pending) == (ReplyState.GONE, ())
        model.assert_not_awaited()
        client.room_send.assert_not_awaited()
        assert await principal.pending() == ()
    finally:
        await reopened.close()


@pytest.mark.parametrize("thread_id", [_THREAD, None], ids=["thread", "room"])
@pytest.mark.parametrize("has_placeholder", [False, True], ids=["unstarted", "started"])
async def test_first_sync_gap_discards_plugin_answer_before_sending_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    thread_id: str | None,
    has_placeholder: bool,
) -> None:
    """Replay must repair the room before trusting the selected revision, even without a thread."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    try:
        bot = _bot(tmp_path, journal_store=store)
        client = _serve(bot, _ROOM, _REQUESTER)
        if has_placeholder:
            source_id, placeholder, _ = await _start_plugin_answer_reply(bot, client, thread_id=thread_id)
        else:
            source_id = (await _answered_edit(bot, thread_id=thread_id)).event_id
            placeholder = None
    finally:
        await store.close()

    reopened = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        client = _serve(restarted, _ROOM, _REQUESTER)
        await restarted._take_over_replies()
        principal = restarted.journal_principal()
        # First sync records a gap, not the redaction itself. Only /messages returns it.
        assert await record_room_history_recovery(principal, _ROOM) is not None
        selection = await principal.stored_selection(source_id)
        assert selection is not None
        assert (selection.thread_id, selection.selected_value) == (thread_id, "circle")
        client.room_messages.return_value = nio.RoomMessagesResponse(
            _ROOM,
            [_prompt_redaction("$revision")],
            "start",
            None,
        )
        client.room_redact.return_value = nio.RoomRedactResponse(event_id="$remove-placeholder", room_id=_ROOM)
        model = AsyncMock(return_value="deleted prompt should not run")
        monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))

        await restarted._journal_dispatcher.drain_once()
        await _drain_selections(restarted)
        assert await wait_for_background_tasks(timeout=5, owner=restarted._runtime_view)
        client.room_send.assert_not_awaited()
        model.assert_not_awaited()
        client.room_messages.assert_awaited_once()
        assert await principal.room_history_recovery(_ROOM) is None
        assert await principal.deleted_event_ids(_ROOM, (_QUESTION, "$revision")) == frozenset({"$revision"})
        await _assert_scrubbed_answer(restarted, source_id)
        if placeholder is None:
            client.room_redact.assert_not_awaited()
        else:
            client.room_redact.assert_awaited_once_with(_ROOM, placeholder, reason="Reply removed")
    finally:
        await reopened.close()


@_redaction_targets
@pytest.mark.parametrize("replay", [True, False], ids=["after-replay", "receipt-only"])
@pytest.mark.parametrize("history", ["truncated", "before-first-sync"])
async def test_unverified_history_retires_receipt_for_deleted_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    replay: bool,
    history: str,
) -> None:
    """An exact read can invalidate a committed answer without any journal tombstone."""
    bot, client = _served_bot(tmp_path)
    client.room_send.side_effect = OSError("Offline before Matrix accepted the receipt")
    source = await _answered_edit(bot, thread_id=None)
    client.room_send.assert_awaited_once()
    client.room_send.reset_mock()
    client.room_send.side_effect = None
    client.room_send.return_value = nio.RoomSendResponse("$receipt", _ROOM)
    principal = bot.journal_principal()
    if history == "truncated":
        await _exhaust_answer_gap(bot, client)
    else:
        bot._first_sync_done = False
        assert await principal.room_history_recovery(_ROOM) is None
    edit = interactive_edit(_QUESTION, "Pick a shape", "circle", source_event_id="$turn")
    client.room_get_event.side_effect = lambda _, eid: _prompt_point_read(
        bot,
        eid,
        content=edit if eid == "$revision" else {},
        redacted=eid == target,
    )
    model = AsyncMock(return_value="deleted prompt should not run")
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))

    if replay:
        await bot._journal_dispatcher.drain_once()
        await _drain_selections(bot)
        assert await wait_for_background_tasks(timeout=5, owner=bot._runtime_view)
        await _assert_scrubbed_answer(bot, source.event_id)
    assert not await principal.deleted_event_ids(_ROOM, (_QUESTION, "$revision"))

    if history == "before-first-sync" and replay:
        # A durable replayed completes_sync marker wakes delivery before any fresh frame.
        await bot._on_ingestion_frame_completion(receipt_new=False)
        assert not bot.first_sync_complete
        assert await wait_for_background_tasks(timeout=5, owner=bot._runtime_view)
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    outcome = await gateway.recover_deliveries()
    client.room_send.assert_not_awaited()
    assert outcome.complete
    assert outcome.recovered == 0
    receipt = await principal.load_matrix_delivery(
        delivery_id=interactive_answer_delivery_id("$revision"),
        stage=WriteStage.FINAL,
    )
    assert receipt is not None
    assert receipt.retired
    assert receipt.acknowledged_event_id is None
    assert await principal.is_pending(source.event_id) is not replay
    model.assert_not_awaited()
    if history == "before-first-sync":
        client.room_messages.assert_not_awaited()


async def test_plugin_answer_rechecks_selection_after_history_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revision redacted during history refresh must invalidate the source despite the surviving question."""
    bot, client = _served_bot(tmp_path)
    source = await _answered_edit(bot)
    principal = bot.journal_principal()
    client.room_send.reset_mock()
    send = client.room_send.side_effect

    async def send_then_gap(*, content: dict[str, object], **kwargs: object) -> nio.RoomSendResponse:
        response = send(content=content, **kwargs)
        if content["body"] == "Thinking...":
            assert await record_room_history_recovery(principal, _ROOM) is not None
        return response

    client.room_send.side_effect = send_then_gap
    client.room_messages.return_value = nio.RoomMessagesResponse(_ROOM, [_prompt_redaction("$revision")], "start", None)
    client.room_redact.return_value = nio.RoomRedactResponse(event_id="$remove-placeholder", room_id=_ROOM)
    model = AsyncMock(return_value="deleted prompt should not run")
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))

    await bot._journal_dispatcher.drain_once()
    await _drain_selections(bot)
    assert await wait_for_background_tasks(timeout=5, owner=bot._runtime_view)
    model.assert_not_awaited()
    client.room_send.assert_awaited_once()
    assert client.room_send.await_args.kwargs["content"]["body"] == "Thinking..."
    client.room_redact.assert_awaited_once_with(_ROOM, "$sent2", reason="Reply removed")
    assert await principal.deleted_event_ids(_ROOM, (_QUESTION, "$revision")) == frozenset({"$revision"})
    await _assert_scrubbed_answer(bot, source.event_id)


async def test_redacted_plugin_answer_leaves_approval_held_source_owned(tmp_path: Path) -> None:
    """Taking over an approval-held reply does not give prompt redaction ownership of its source."""
    bot, _ = _served_bot(tmp_path)
    source = await _answered_edit(bot)
    principal = bot.journal_principal()
    continuation = await paused_for_approval(
        principal,
        approval_continuation(
            entity_name=bot.agent_name,
            room_id=_ROOM,
            thread_id=_THREAD,
            sources=_answer_sources(source.event_id),
        ),
    )
    assert continuation is not None
    await bot._take_over_replies()
    await _redact_sdk_prompt(bot, "$revision")
    assert await principal.stored_selection(source.event_id) is None
    assert await principal.is_pending(source.event_id)
    assert await principal.approvals.approval_continuation(continuation.approval_id) is not None
    assert await bot._reply_runtime.deletions_ended() == ()


@_redaction_targets
async def test_redaction_leaves_a_running_plugin_answer_free_to_pause(tmp_path: Path, target: str) -> None:
    """Deleting the replay snapshot must not take a pending source away from its live reply span."""
    bot, client = _served_bot(tmp_path)
    source_event_id, placeholder, reply_id = await _start_plugin_answer_reply(bot, client)
    principal = bot.journal_principal()
    reply = await principal.replies.load(reply_id)
    assert reply is not None
    assert reply.state == ReplyState.ACTIVE
    assert reply.current_span_id is not None
    span = await principal.replies.span(reply.current_span_id)
    assert span is not None

    await _redact_sdk_prompt(bot, target)
    assert await principal.stored_selection(source_event_id) is None
    assert await principal.is_pending(source_event_id)
    continuation = await pause_shown_reply(
        principal,
        approval_continuation(
            entity_name=bot.agent_name,
            room_id=_ROOM,
            thread_id=_THREAD,
            response_event_id=placeholder,
            requester_id=_REQUESTER,
            sources=span.sources,
        ),
        span,
    )
    assert continuation is not None
    assert continuation.sources == _answer_sources(source_event_id)
    paused = await principal.replies.load(reply_id)
    assert paused is not None
    assert paused.state == ReplyState.PAUSED


async def test_config_reload_hook_can_fail_fast_and_retry_an_interactive_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real reload must finish even when one of its own hooks attempts to reserve admission."""
    bot, client = await _served_prompt(tmp_path)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    gate = runtime.response_admission_gate
    assert not gate.closed
    examined: list[str] = []
    lookup = EventJournalStore.interactive_question_owner

    async def record_lookup(store: EventJournalStore, event_id: str) -> QuestionOwner | None:
        examined.append(event_id)
        return await lookup(store, event_id)

    monkeypatch.setattr(EventJournalStore, "interactive_question_owner", record_lookup)
    refused: list[str] = []

    @hook("config:reloaded")
    async def answer_during_reload(_ctx: ConfigReloadedContext) -> None:
        assert gate.closed
        for event_id in (_QUESTION, "$missing"):
            with pytest.raises(RuntimeError, match="temporarily closed to new interactive answers"):
                await answer_interactive_question(event_id, 1, revision_event_id=event_id, acting_user_id=_REQUESTER)
            refused.append(event_id)

    candidate = runtime.config.model_copy(update={"administrators": ["@admin:localhost"]})
    runtime.hook_registry_state.registry = runtime.hook_registry.with_callbacks((answer_during_reload,))

    async def apply(_old: Config, plan: ConfigUpdatePlan) -> bool:
        # Keep the bot and prompt; use the real coordinator and awaited observer dispatch.
        runtime.config = plan.new_config
        await runtime._emit_config_reloaded(plan, set())
        return True

    monkeypatch.setattr(runtime.config_reload, "apply_update_plan", apply)
    monkeypatch.setattr(
        runtime.config_reload,
        "load_config",
        Mock(return_value=ConfigLoad(candidate, "candidate", None, False)),
    )
    async with asyncio.timeout(2):
        assert await runtime.config_reload._update_config() is True
    assert refused == [_QUESTION, "$missing"]
    assert not examined
    client.joined_members.assert_not_awaited()
    assert not await bot.journal_principal().pending()
    assert not gate.closed
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).selected_value == "blue"
    assert examined == [_QUESTION]
    assert gate.in_flight_response_count == 0


def _wire_send_state(client: AsyncMock, event: object) -> _RoomStateResponse:
    response = _RoomStateResponse.from_dict([*client.room_get_state.return_value.events, event], _ROOM)
    assert isinstance(response, _RoomStateResponse)
    return response


@pytest.mark.parametrize(
    ("event_type", "message"),
    [
        ("m.room.power_levels", "Unable to read live room send state"),
        ("m.room.encryption", _HISTORY_ERROR),
        ("m.room.create", _HISTORY_ERROR),
        (None, _HISTORY_ERROR),
    ],
    ids=["power", "encryption", "create", "untyped"],
)
async def test_answer_fails_closed_when_send_state_decoder_drops_an_event(
    tmp_path: Path,
    event_type: str | None,
    message: str,
) -> None:
    """An incomplete fallback state response must not turn missing authorization data into defaults."""
    bot, client = await _served_prompt(tmp_path)
    # The fallback decoder accepts the valid create, but drops this entry without wire fields.
    client.room_get_state.return_value = _wire_send_state(
        client,
        {"type": event_type} if event_type is not None else None,
    )
    with pytest.raises(RuntimeError, match=message):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


async def test_answer_can_use_fallback_state_when_only_unrelated_state_was_dropped(tmp_path: Path) -> None:
    """A dropped room topic does not make send authorization incomplete."""
    _, client = await _served_prompt(tmp_path)
    client.room_get_state.return_value = _wire_send_state(client, {"type": "m.room.topic"})
    assert (
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    ).status == "answered"


async def test_answer_fails_closed_for_invalid_v12_power_levels(tmp_path: Path) -> None:
    """An integer string is malformed in v12, even if it would otherwise allow the answer."""
    bot, client = await _served_prompt(tmp_path)
    _set_power(client, _ROOM, levels={"users_default": "50", "events_default": 50})
    with pytest.raises(RuntimeError, match="Unable to read live room send state"):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize(
    "failure",
    [
        "transport",
        "wrong-room",
        "server-error",
        "no-policy",
        "invalid-policy",
        "no-create",
        "invalid-encryption",
        "walk",
    ],
)
async def test_answer_fails_closed_when_history_visibility_cannot_be_verified(tmp_path: Path, failure: str) -> None:
    """Unverified visibility is an operational failure, never permission to claim."""
    bot, client = await _served_prompt(tmp_path)
    state = client.room_get_state.return_value
    match failure:
        case "transport":
            client.room_get_state.side_effect = OSError("Matrix unavailable")
        case "wrong-room":
            client.room_get_state.return_value = nio.RoomGetStateError(
                "Forbidden",
                "M_FORBIDDEN",
                room_id="!other:localhost",
            )
        case "server-error":
            client.room_get_state.return_value = nio.RoomGetStateError(
                "Offline",
                "M_UNKNOWN",
                room_id=_ROOM,
                http_status=503,
            )
        case "no-policy":
            state.events = [event for event in state.events if event["type"] != "m.room.create"]
        case "no-create":
            _set_power(client, _ROOM, history=("shared", 1))
            state = client.room_get_state.return_value
            state.events = [event for event in state.events if event["type"] != "m.room.create"]
        case "invalid-policy":
            state.events.append(
                {
                    "type": "m.room.history_visibility",
                    "state_key": "",
                    "origin_server_ts": 1,
                    "content": {},
                },
            )
        case "invalid-encryption":
            _set_power(client, _ROOM, encrypted=True)
            client.room_get_state.return_value.events.append(
                {"type": "m.room.encryption", "state_key": "other", "content": None},
            )
        case "walk":
            _set_power(
                client,
                _ROOM,
                member_events=(_member(bot.matrix_id.full_id), _member(_REQUESTER, replaces="$prior")),
            )
            client.room_get_event.side_effect = [nio.RoomGetEventError("Offline", "M_UNKNOWN", http_status=503)]
    with pytest.raises(RuntimeError, match=_HISTORY_ERROR):
        await answer_interactive_question(_QUESTION, 1, revision_event_id=_QUESTION, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.parametrize("absence", ["forbidden", "room-not-found", "bot-left", "requester-left"])
async def test_answer_hides_prompt_when_history_state_no_longer_confirms_membership(
    tmp_path: Path,
    absence: str,
) -> None:
    """A stale joined-members roster is insufficient if the later state shows a departure."""
    bot, client = await _served_prompt(tmp_path)
    match absence:
        case "forbidden":
            client.room_get_state.return_value = nio.RoomGetStateError(
                "Forbidden",
                "M_FORBIDDEN",
                room_id=_ROOM,
                http_status=403,
            )
        case "room-not-found":
            client.room_get_state.return_value = nio.RoomGetStateError(
                "Unknown room",
                "M_NOT_FOUND",
                room_id=_ROOM,
                http_status=404,
            )
        case "bot-left":
            _set_power(client, _ROOM, member_events=(_member(_REQUESTER),))
        case "requester-left":
            _set_power(client, _ROOM, member_events=(_member(bot.matrix_id.full_id),))
    assert await answer_interactive_question(
        _QUESTION,
        1,
        revision_event_id=_QUESTION,
        acting_user_id=_REQUESTER,
    ) == InteractiveAnswerResult(
        "not_found",
    )
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()
