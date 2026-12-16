"""Trusted plugin answers claim the very same Matrix prompt as on-room replies."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom.authorization import ReplyMembershipPendingError
from mindroom.config.access import ResponderAccessConfig
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.event_journal.store import EventJournalStore
from mindroom.goal_admission import admit_goal
from mindroom.interactive_models import INTERACTIVE_PROMPT_KEY
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.orchestration.plugin_actions import bind_plugin_runtime
from mindroom.plugin_api import InteractiveAnswerRefusedError, answer_interactive_question
from mindroom.reply_lifecycle import WriteStage
from mindroom.response_sources import Unclaimed, UnclaimedReason
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.invocation import ToolCall
from tests.bot_helpers import unique_room_send_responses
from tests.contacts.test_admission import CAROL, CONTACT_ROOM, _contact, _setup
from tests.contacts.test_turns import _bot as _contact_bot
from tests.journal_membership_helpers import admit_room_membership
from tests.response_runner_helpers import _bot
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.test_event_journal_store import admit, interactive_edit, projection, reaction_content
from tests.test_generated_agents import CO_OWNER, OWNER

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.reply_turn.request import ResponseRequest

_ROOM = "!room:localhost"
_REQUESTER = "@user:localhost"
_BRIDGE = "@bridge:localhost"
_QUESTION = "$question"
_THREAD = "$root"


@pytest.fixture(autouse=True)
def _unbind_plugin_runtime() -> Iterator[None]:
    yield
    bind_plugin_runtime(None)


def _serve(bot: AgentBot, room_id: str, *joined: str) -> AsyncMock:
    bot.running = True
    bind_plugin_runtime(bot.orchestrator)
    client = cast("AsyncMock", bot.client)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(user, None, None) for user in (bot.matrix_id.full_id, *joined)],
        room_id=room_id,
    )
    _set_power(client, room_id)
    unique_room_send_responses(client)
    return client


def _set_power(
    client: AsyncMock,
    room_id: str,
    *,
    levels: dict[str, object] | None = None,
    encrypted: bool = False,
) -> None:
    events = [
        {"type": "m.room.create", "state_key": "", "sender": "@creator:localhost", "content": {"room_version": "12"}},
        {"type": "m.room.power_levels", "state_key": "", "content": levels or {}},
    ]
    if encrypted:
        events.append({"type": "m.room.encryption", "state_key": "", "content": {}})
    client.room_get_state.return_value = nio.RoomGetStateResponse(events=events, room_id=room_id)


async def _prompt(bot: AgentBot, room_id: str = _ROOM) -> None:
    store = bot.journal_principal()
    await admit(store, "$turn", room_id=room_id, thread_id=_THREAD, sender=_REQUESTER)
    await admit(
        store,
        _QUESTION,
        room_id=room_id,
        thread_id=_THREAD,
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


def _assert_receipt(client: AsyncMock, sender: str) -> None:
    client.room_send.assert_awaited_once()
    notice = client.room_send.call_args.kwargs["content"]
    assert notice["msgtype"] == "m.notice"
    assert notice["m.mentions"] == {}
    assert notice["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": _THREAD,
        "is_falling_back": False,
        "m.in_reply_to": {"event_id": _QUESTION},
    }
    assert "com.mindroom.original_sender" not in notice
    assert "com.mindroom.source_kind" not in notice
    views = ingestion_timeline_views(
        room_id=_ROOM,
        source={
            "type": "m.room.message",
            "event_id": "$receipt",
            "sender": sender,
            "origin_server_ts": 3000,
            "content": notice,
        },
        self_sender=sender,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert views is not None
    assert views[0].event_class is EventClass.CONTEXT_ONLY


@pytest.mark.asyncio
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
        await answer_interactive_question(_QUESTION, 3, acting_user_id=_REQUESTER)
    first, second = await asyncio.gather(
        *(answer_interactive_question(_QUESTION, " 🔴 ", acting_user_id=_REQUESTER) for _ in range(2)),
    )
    assert {first.status, second.status} == {"answered", "already_answered"}
    (winner,) = (result for result in (first, second) if result.status == "answered")
    assert (winner.selected_key, winner.selected_label, winner.selected_value) == ("🔴", "Red", "red")
    _assert_receipt(client, bot.matrix_id.full_id)
    await store.backend.close()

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
        await runner.handoff_runtime_source(source)
        await runner.handoff_runtime_source(source)
        await runner.inbox.wait_for_source_owned_inbox_responses()
        generated.assert_awaited_once()
        request: ResponseRequest = generated.await_args.args[0]
        assert request.response_envelope.origin.may_answer_interactive_prompt
        assert request.response_envelope.origin.transport_sender_id == _REQUESTER
        assert request.history_boundary_event_id == source.event_id
        assert request.visible_event_ids == ()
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
        await restarted_store.backend.close()


@pytest.mark.asyncio
async def test_one_joined_alias_must_have_send_power_even_in_an_encrypted_room(tmp_path: Path) -> None:
    """Never combine a joined read-only alias with the elevated powers of an unjoined canonical user."""
    bot = _bot(tmp_path)
    bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    client = _serve(bot, _ROOM, _BRIDGE)
    await _prompt(bot)
    levels = {
        "users": {_REQUESTER: 100, _BRIDGE: 50},
        "events_default": 100,
        "events": {"m.room.reaction": 50, "m.room.encrypted": 100},
    }
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 12, acting_user_id=_REQUESTER)
    client.room_send.assert_not_awaited()
    levels["events"]["m.room.encrypted"] = 50
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    answer = await answer_interactive_question(_QUESTION, "blue", acting_user_id=_REQUESTER)
    assert answer.status == "answered"
    assert answer.selected_value == "blue"
    client.room_send.assert_not_awaited()  # The cached room is still plaintext.
    (pending,) = await bot.journal_principal().pending()
    assert pending.sender == _BRIDGE
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 1, acting_user_id="@outsider:localhost")
    assert (await answer_interactive_question(_QUESTION, "2", acting_user_id=_REQUESTER)).status == "already_answered"


@pytest.mark.asyncio
async def test_contact_room_admits_parties_and_preserves_owner(tmp_path: Path) -> None:
    """A counterparty's physical identity survives the contact owner's substitution; strangers cannot select."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    bot = _contact_bot(config, paths)
    config.agents[bot.agent_name].access = ResponderAccessConfig(users=[OWNER, CO_OWNER, CAROL])
    _serve(bot, CONTACT_ROOM, OWNER, CO_OWNER, CAROL)
    await _prompt(bot, CONTACT_ROOM)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=CAROL)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=OWNER)).status == "answered"
    (source,) = await bot.journal_principal().pending()
    assert source.sender == OWNER
    assert source.source["contact_owner_id"] == source.source["run_requester_id"] == CO_OWNER


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unresolved_grant_and_departure_never_claim_a_prompt(tmp_path: Path) -> None:
    """Reply membership remains an independent check; a leave during authorization takes the durable fence."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(current_room_members=True)
    with pytest.raises(ReplyMembershipPendingError):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    principal = bot.journal_principal()
    successful_state = client.room_get_state.return_value

    async def depart(room_id: str) -> nio.RoomGetStateResponse:
        await admit_room_membership(principal, room_id, "leave")
        return successful_state

    client.room_get_state.side_effect = depart
    with pytest.raises(RuntimeError, match="membership has ended"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert not any(event.kind is EventKind.INTERACTIVE_ANSWER for event in await principal.pending())
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_plugin_answer_validates_before_lookup(tmp_path: Path) -> None:
    """Reject tool calls, malformed values, and non-human identities even for an unknown question."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    with bind_current_tool_call(Mock(spec=ToolCall)), pytest.raises(RuntimeError, match="tool call"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    with pytest.raises(TypeError, match="option"):
        await answer_interactive_question(_QUESTION, True, acting_user_id=_REQUESTER)
    with pytest.raises(ValueError, match="question_event_id"):
        await answer_interactive_question("\0", 1, acting_user_id=_REQUESTER)
    with pytest.raises(InteractiveAnswerRefusedError, match="human"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=bot.matrix_id.full_id)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "not_found"


@pytest.mark.asyncio
async def test_answer_waits_for_prompt_edit_and_contends_with_native_reaction(tmp_path: Path) -> None:
    """Only the installed revision can be answered, and both entry points consume it once."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    principal = bot.journal_principal()
    edited = interactive_edit(_QUESTION, "Choose a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", edited[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await principal.enqueue_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        room_id=_ROOM,
        thread_id=_THREAD,
        payload=edited,
        edits_event_id=_QUESTION,
    )
    assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
    with pytest.raises(RuntimeError, match="delivery projection is pending"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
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
                event_class=EventClass.CONTEXT_ONLY,
                content=edited,
            ),
        ),
    )
    with pytest.raises(ValueError, match="current interactive question"):
        await answer_interactive_question(_QUESTION, "blue", acting_user_id=_REQUESTER)
    await admit(
        principal,
        "$reaction",
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=_REQUESTER,
        kind=EventKind.REACTION,
        ts=4000,
        content=reaction_content(_QUESTION, "1"),
    )
    native, plugin = await asyncio.gather(
        principal.claim_interactive_reaction(source_event_id="$reaction"),
        answer_interactive_question(_QUESTION, "1", acting_user_id=_REQUESTER),
    )
    if native is not None:
        assert native.selected_value == "circle"
        assert plugin.status == "already_answered"
        client.room_send.assert_not_awaited()
    else:
        assert plugin.status == "answered"
        assert plugin.selected_value == "circle"
        client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_departure_settles_an_answer_committed_before_dispatch(tmp_path: Path) -> None:
    """A synthetic answer cannot resume under a later room membership."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    principal = bot.journal_principal()
    await admit_room_membership(principal, _ROOM, "join")
    await _prompt(bot)
    client.room_send.side_effect = OSError("Matrix unavailable")
    assert (await answer_interactive_question(_QUESTION, 2, acting_user_id=_REQUESTER)).status == "answered"
    client.room_send.assert_awaited_once()
    (source,) = await principal.pending()
    await admit_room_membership(principal, _ROOM, "leave")
    await admit_room_membership(principal, _ROOM, "join")
    assert not await principal.is_pending(source.event_id)
