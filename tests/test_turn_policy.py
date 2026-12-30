"""Unit tests for the pure turn policy decisions in turn_policy.py.

These are characterization tests for TurnPolicy.plan_turn: they pin down the
current ignore/route/respond behavior so the planned refactor of this layer
has a direct safety net that does not go through bot-level integration tests.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.authorization import ReplyMembershipPendingError
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.commands.parsing import command_parser
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, RoomConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import RouterConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import ROUTER_AGENT_NAME, SKIP_MENTIONS_KEY, TEAM_MEMBERS_CONTENT_KEY
from mindroom.conversation_resolver import MessageContext
from mindroom.custom_tools.thread_move import _plan_thread_copy
from mindroom.dispatch_source import ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry, persisted_owner_matrix_id
from mindroom.event_journal import journal_rows
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import ResponseRole
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.logging_config import get_logger
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.message_target import MessageTarget
from mindroom.teams.formation import TeamIntent, TeamMemberStatus, TeamOutcome
from mindroom.teams.spec import TeamMode
from mindroom.thread_utils import (
    analyze_message_mentions,
    get_agents_in_thread,
    get_last_thread_responder,
    history_mentioned_user_ids,
)
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import DispatchPlan, PreparedDispatch, TurnPolicy
from mindroom.turn_record import SourceDisposition, TurnRecord
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.turn_store import TurnStore, TurnStoreDeps
from tests.access_schema_support import (
    joined_members_response,
    membership_index,
    refresh_memberships,
    with_responder_access,
)
from tests.authorization_helpers import (
    make_test_turn_policy_deps,
)
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fakes import ReadyRuntime, ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.turn_inputs import request_envelope
from tests.support.turn_mocks import make_visible_message
from tests.test_event_journal_store import message as journal_message

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.agent import RoomReplyMode
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.turn_policy import _ResponderAvailability

_ROOM_ID = "!test:localhost"
_SENDER = "@user:localhost"
_EVENT_ID = "$event:localhost"


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Two-agent config bound to isolated runtime paths."""
    return bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path),
    )


def _policy_for(
    config: Config,
    agent_name: str,
    *,
    steward: str | None = ROUTER_AGENT_NAME,
    journal_store: EventJournalStore | None = None,
) -> TurnPolicy:
    """Return one bot's policy in a process whose rooms have ``steward`` as their steward."""
    runtime_paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, runtime_paths)
    orchestrator = ready_runtime(config, runtime_paths, journal_store=journal_store)
    orchestrator.steward = steward
    return TurnPolicy(
        make_test_turn_policy_deps(
            runtime=BotRuntimeState(
                orchestrator=orchestrator,
                client=make_matrix_client_mock(),
            ),
            logger=get_logger("test_turn_policy"),
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            matrix_id=registry.current_id(agent_name),
        ),
    )


def _entity_id(config: Config, entity_name: str) -> MatrixID:
    return entity_identity_registry(config, runtime_paths_for(config)).current_id(entity_name)


def _room_with_members(*user_ids: str, room_id: str = _ROOM_ID) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id, "@mindroom_general:localhost")
    for user_id in user_ids:
        room.add_member(user_id, user_id, None)
    return room


def _context(
    *,
    mentioned: list[MatrixID] | None = None,
    am_i_mentioned: bool = False,
    thread_id: str | None = None,
    thread_history: list[ResolvedVisibleMessage] | None = None,
    full_history: bool = True,
) -> MessageContext:
    history: object = thread_history or []
    if full_history:
        history = thread_history_result(thread_history or [], is_full_history=True)
    return MessageContext(
        am_i_mentioned=am_i_mentioned,
        is_thread=thread_id is not None,
        thread_id=thread_id,
        thread_history=history,
        mentioned_agents=mentioned or [],
        has_non_agent_mentions=False,
    )


def _dispatch(
    context: MessageContext,
    *,
    agent_name: str,
    room_id: str = _ROOM_ID,
    requester: str = _SENDER,
    prompt: str = "hello agents",
) -> PreparedDispatch:
    target = MessageTarget.resolve(room_id, context.thread_id, _EVENT_ID)
    envelope = request_envelope(
        room_id=room_id,
        reply_to_event_id=_EVENT_ID,
        thread_id=context.thread_id,
        prompt=prompt,
        user_id=requester,
        target=target,
        agent_name=agent_name,
    )
    return PreparedDispatch(
        requester_user_id=requester,
        context=context,
        target=target,
        correlation_id="corr-test",
        envelope=envelope,
    )


def _text_event(body: str) -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "content": {"body": body, "msgtype": "m.text"},
            "event_id": _EVENT_ID,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


async def _plan(
    policy: TurnPolicy,
    room: nio.MatrixRoom,
    dispatch: PreparedDispatch,
    *,
    has_active_response: bool = False,
) -> object:
    return await policy.plan_turn(
        room,
        dispatch,
        has_active_response_for_target=lambda _target: has_active_response,
    )


@pytest.mark.asyncio
async def test_mentioned_agent_responds_individually(config: Config) -> None:
    """A direct mention of one agent yields an individual respond plan."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    context = _context(mentioned=[_entity_id(config, "general")], am_i_mentioned=True)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "respond"
    assert plan.response_action is not None
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
async def test_mention_of_other_agent_is_ignored(config: Config) -> None:
    """An agent must stay silent when only another agent is mentioned."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    context = _context(mentioned=[_entity_id(config, "research")])

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "ignore"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("sender_allowed", [True, False])
async def test_mentioned_agent_not_configured_for_room_rejects_only_allowed_senders(
    tmp_path: Path,
    sender_allowed: bool,
) -> None:
    """A joined agent that a configured room does not list explains itself only to senders it accepts."""
    config = bind_runtime_paths(
        with_responder_access(
            Config(
                agents={
                    "general": AgentConfig(display_name="General"),
                    "research": AgentConfig(display_name="Research", rooms=[_ROOM_ID]),
                },
            ),
            "general",
            users=[_SENDER if sender_allowed else "@owner:localhost"],
        ),
        test_runtime_paths(tmp_path),
    )
    config.agents["research"].access = ResponderAccessConfig(users=[_SENDER])
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    context = _context(mentioned=[_entity_id(config, "general")], am_i_mentioned=True)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    if not sender_allowed:
        assert plan.kind == "ignore"
        return
    assert plan.kind == "respond"
    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert plan.response_action.rejection_message == (
        "This room is managed in the MindRoom configuration, and I'm not one of its agents, so I can't answer here. "
        "To talk to me, create a new room and invite me. In this room, you can ask Research."
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("case", ["explained", "sender_denied", "not_joined"])
async def test_team_mention_with_agent_not_configured_for_room_explains_it(tmp_path: Path, case: str) -> None:
    """Only a team request rejected solely by the configured room's boundary gets the room explanation."""
    general_users = ["@owner:localhost"] if case == "sender_denied" else [_SENDER]
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", access=ResponderAccessConfig(users=general_users)),
                "research": AgentConfig(
                    display_name="Research",
                    rooms=[_ROOM_ID],
                    access=ResponderAccessConfig(users=[_SENDER]),
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    members = [_SENDER, _entity_id(config, "research").full_id]
    if case != "not_joined":
        members.append(_entity_id(config, "general").full_id)
    room = _room_with_members(*members)
    mentioned = [_entity_id(config, "general"), _entity_id(config, "research")]

    owner_plan = await _plan(
        _policy_for(config, "research"),
        room,
        _dispatch(_context(mentioned=mentioned, am_i_mentioned=True), agent_name="research"),
    )
    other_plan = await _plan(
        _policy_for(config, "general"),
        room,
        _dispatch(_context(mentioned=mentioned, am_i_mentioned=True), agent_name="general"),
    )

    assert owner_plan.kind == "respond"
    assert owner_plan.response_action is not None
    assert owner_plan.response_action.kind == "reject"
    if case == "explained":
        assert owner_plan.response_action.rejection_message == (
            "This room is managed in the MindRoom configuration, and General isn't one of its agents, so it can't "
            "answer here. To talk to General, create a new room and invite it. In this room, you can ask Research."
        )
    else:
        assert owner_plan.response_action.rejection_message == owner_plan.response_action.form_team.reason
    assert other_plan.kind == "ignore"


@pytest.mark.asyncio
@pytest.mark.parametrize("mention_research", [False, True])
async def test_unmentioned_agent_not_configured_for_room_stays_silent(config: Config, mention_research: bool) -> None:
    """An agent that a configured room does not list never volunteers the rejection."""
    config.agents["research"].rooms = [_ROOM_ID]
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    context = _context(mentioned=[_entity_id(config, "research")] if mention_research else None)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "ignore"


@pytest.mark.asyncio
async def test_unmentioned_room_message_with_multiple_responders_is_ignored(config: Config) -> None:
    """With several visible responders, no agent self-selects for an untagged room message."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)

    plan = await _plan(policy, room, _dispatch(_context(), agent_name="general"))

    assert plan.kind == "ignore"


@pytest.mark.asyncio
async def test_unmentioned_room_message_with_single_responder_responds(config: Config) -> None:
    """The only visible responder answers untagged room messages."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id)

    plan = await _plan(policy, room, _dispatch(_context(), agent_name="general"))

    assert plan.kind == "respond"
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
async def test_thread_continuation_by_sole_thread_agent_responds(config: Config) -> None:
    """An agent keeps answering an untagged thread it already owns."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    history = [
        make_visible_message(sender=_SENDER, body="please help"),
        make_visible_message(sender=_entity_id(config, "general").full_id, body="sure thing"),
    ]
    context = _context(thread_id="$thread:localhost", thread_history=history)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "respond"
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
async def test_configured_team_continues_its_own_thread(config: Config) -> None:
    """A configured team's earlier reply counts only as itself, even with old member metadata."""
    paths = runtime_paths_for(config)
    config.teams["dev_team"] = TeamConfig(display_name="Dev Team", role="Develop", agents=["general", "research"])
    config = bind_runtime_paths(config, paths)
    team_id = _entity_id(config, "dev_team")
    room = _room_with_members(_SENDER, team_id.full_id, *(_entity_id(config, name).full_id for name in config.agents))
    history = [
        make_visible_message(sender=_SENDER, body="Compare the sketches"),
        make_visible_message(
            sender=team_id.full_id,
            body="Here is our comparison",
            content={TEAM_MEMBERS_CONTENT_KEY: ["general", "research"]},
        ),
    ]
    assert get_agents_in_thread(history, config, paths) == [team_id]
    assert get_last_thread_responder(history, config, paths) == "dev_team"

    context = _context(thread_id="$thread:localhost", thread_history=history)
    for name in ("dev_team", "general", "research", ROUTER_AGENT_NAME):
        policy = _policy_for(config, name)
        plan = await _plan(policy, room, _dispatch(context, agent_name=name))
        if name == "dev_team":
            assert plan.kind == "respond"
            assert policy.effective_response_action(plan.response_action).kind == "team"
        else:
            assert plan.kind == "ignore"


@pytest.mark.asyncio
async def test_routed_team_cannot_enlist_a_private_agent(config: Config) -> None:
    """Inference cannot enlist a private responder, either at selection or when a route arrives."""
    config.agents["research"].private = AgentPrivateConfig(per="user")
    shared, private = (_entity_id(config, name) for name in ("general", "research"))
    members = [shared, private]
    policy = _policy_for(config, "general")
    resolution = policy.resolve_routed_team(members, members)
    assert resolution.outcome is TeamOutcome.REJECT
    assert resolution.eligible_members == [shared]
    assert resolution.member_statuses[1].status is TeamMemberStatus.UNSUPPORTED_FOR_TEAM

    room = _room_with_members(_SENDER, shared.full_id, private.full_id)
    context = _context(mentioned=members, am_i_mentioned=True, thread_id="$thread:localhost")
    explicit = _dispatch(context, agent_name="general")
    explicit_plan = await _plan(policy, room, explicit)
    assert explicit_plan.response_action.kind == "team"
    routed_plan = await _plan(policy, room, replace(explicit, routed_team=True))
    assert routed_plan.response_action.kind == "reject"
    assert routed_plan.response_action.form_team.eligible_members == [shared]


@pytest.mark.asyncio
async def test_thread_owned_by_other_agent_is_ignored(config: Config) -> None:
    """An agent must not hijack an untagged thread owned by a different agent."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    history = [
        make_visible_message(sender=_SENDER, body="please help"),
        make_visible_message(sender=_entity_id(config, "research").full_id, body="on it"),
    ]
    context = _context(thread_id="$thread:localhost", thread_history=history)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "ignore"


@pytest.mark.asyncio
@pytest.mark.parametrize("steward", [ROUTER_AGENT_NAME, "general"])
@pytest.mark.parametrize("multiple_humans", [False, True])
async def test_only_steward_routes_multi_agent_thread(
    config: Config,
    steward: str,
    multiple_humans: bool,
) -> None:
    """Only the steward can route two participating agents, and only for a single human."""
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    history = [
        make_visible_message(sender=_SENDER, body="Compare the two sketches"),
        make_visible_message(sender=_entity_id(config, "general").full_id, body="Use the first"),
        make_visible_message(sender=_entity_id(config, "research").full_id, body="Use the second"),
    ]
    if multiple_humans:
        history.append(make_visible_message(sender="@alice:localhost", body="I agree"))
    context = _context(thread_id="$thread:localhost", thread_history=history)
    for name in (ROUTER_AGENT_NAME, "general", "research"):
        plan = await _plan(_policy_for(config, name, steward=steward), room, _dispatch(context, agent_name=name))
        assert plan.kind == ("route" if name == steward and not multiple_humans else "ignore")
        assert plan.response_action is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_steward_routes_a_digit_when_the_prompt_owner_does_not_admit_the_requester(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """Alpha's open prompt for Alice must not swallow Bob's untagged message to Beta and Gamma."""
    alice, bob = "@alice:localhost", "@bob:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "alpha": AgentConfig(display_name="Alpha", access=ResponderAccessConfig(users=[alice])),
                "beta": AgentConfig(display_name="Beta", access=ResponderAccessConfig(users=[alice, bob])),
                "gamma": AgentConfig(display_name="Gamma", access=ResponderAccessConfig(users=[alice, bob])),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    alpha_id = _entity_id(config, "alpha").full_id
    room = _room_with_members(alice, bob, alpha_id, *(_entity_id(config, name).full_id for name in ("beta", "gamma")))
    principal = journal_store.principal(journal_principal_id("alpha", alpha_id))
    prompt = InteractivePrompt("alpha", "Which option?", {"1": "one"}, {"1": "One"}, "$request")
    for event_id, sender, body, metadata in (
        ("$request", alice, "Help me choose", {}),
        ("$question", alpha_id, prompt.question_text, interactive_prompt_content(prompt)),
    ):
        source = _text_event(body).source
        source.update(event_id=event_id, sender=sender)
        source["content"].update(metadata)
        views = ingestion_timeline_views(
            room_id=room.room_id,
            source=source,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await principal.admit(*views)

    policy = _policy_for(config, ROUTER_AGENT_NAME, journal_store=journal_store)
    for requester, kind in ((alice, "ignore"), (bob, "route")):
        dispatch = _dispatch(_context(), agent_name=ROUTER_AGENT_NAME, requester=requester, prompt="1")
        assert await _plan(policy, room, dispatch) == DispatchPlan(kind=kind)


@pytest.mark.asyncio
async def test_untagged_follow_up_after_a_skip_marked_notice_stays_with_the_thread_agent(config: Config) -> None:
    """Agents only a skip-marked notice names, here a failed scheduled task's, form no team on an untagged follow-up."""
    general_id = _entity_id(config, "general").full_id
    room = _room_with_members(_SENDER, general_id, _entity_id(config, "research").full_id)
    notice = {
        "msgtype": "m.text",
        "body": "❌ Scheduled task failed: @general and @research compare notes\nError: timed out",
        SKIP_MENTIONS_KEY: True,
    }
    history = [
        make_visible_message(sender=_SENDER, body="please help", event_id="$thread:localhost"),
        make_visible_message(sender=general_id, body="sure thing", event_id="$reply:localhost"),
        make_visible_message(sender=_entity_id(config, ROUTER_AGENT_NAME).full_id, content=notice),
    ]
    context = _context(thread_id="$thread:localhost", thread_history=history)

    general_plan = await _plan(_policy_for(config, "general"), room, _dispatch(context, agent_name="general"))
    research_plan = await _plan(_policy_for(config, "research"), room, _dispatch(context, agent_name="research"))

    assert general_plan.kind == "respond"
    assert general_plan.response_action.kind == "individual"
    assert research_plan.kind == "ignore"


@pytest.mark.asyncio
async def test_moved_mentions_do_not_form_a_team_on_follow_up(config: Config) -> None:
    """Only the mover participated in this thread; earlier mentions do not form a team."""
    general_id = _entity_id(config, "general").full_id
    research_id = _entity_id(config, "research").full_id
    room = _room_with_members(_SENDER, general_id, research_id)
    tagged = {"msgtype": "m.text", "body": "@general @research compare notes"}
    copies = _plan_thread_copy(
        [make_visible_message(sender=_SENDER, content=tagged), make_visible_message(sender=general_id, body="agreed")],
        entity_name_for_sender={general_id: "general"}.get,
        is_historical_sender=lambda _sender: False,
        mover_id=general_id,
        display_names={},
        mentioned_user_ids=lambda content: history_mentioned_user_ids(content, config, runtime_paths_for(config)),
        turn_restrictions=TurnRestrictions(),
    )
    history = [make_visible_message(sender=general_id, content=copy) for copy, _provenance in copies]
    context = _context(thread_id="$moved:localhost", thread_history=history)

    general_plan = await _plan(_policy_for(config, "general"), room, _dispatch(context, agent_name="general"))
    research_plan = await _plan(_policy_for(config, "research"), room, _dispatch(context, agent_name="research"))

    assert general_plan.kind == "respond"
    assert general_plan.response_action.kind == "individual"
    assert research_plan.kind == "ignore"


@pytest.mark.asyncio
async def test_mentioning_two_agents_forms_explicit_team_for_owner_only(config: Config) -> None:
    """Tagging multiple agents forms one team surfaced by the lowest agent ID."""
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    mentioned = [_entity_id(config, "general"), _entity_id(config, "research")]

    owner_plan = await _plan(
        _policy_for(config, "general"),
        room,
        _dispatch(_context(mentioned=mentioned, am_i_mentioned=True), agent_name="general"),
    )
    other_plan = await _plan(
        _policy_for(config, "research"),
        room,
        _dispatch(_context(mentioned=mentioned, am_i_mentioned=True), agent_name="research"),
    )

    assert owner_plan.kind == "respond"
    assert owner_plan.response_action.kind == "team"
    assert owner_plan.response_action.form_team.intent is TeamIntent.EXPLICIT_MEMBERS
    # Formation is pure: explicitly tagged teams carry the COORDINATE provisional mode.
    assert owner_plan.response_action.form_team.mode is TeamMode.COORDINATE
    assert other_plan.kind == "ignore"


def _with_event_mentions(
    policy: TurnPolicy,
    room: nio.MatrixRoom,
    event: nio.RoomMessageText,
    context: MessageContext,
) -> MessageContext:
    """Build a policy-test context from the room's real mention analysis."""
    deps = policy.deps
    mentions = analyze_message_mentions(
        event.source,
        deps.matrix_id,
        deps.runtime.config,
        deps.runtime_paths,
        room=room,
    )
    return replace(
        context,
        mentioned_agents=mentions.mentioned_agents,
        am_i_mentioned=mentions.am_i_mentioned,
        has_non_agent_mentions=mentions.has_non_agent_mentions,
        unjoined_mentioned_agents=mentions.unjoined_mentioned_agents,
        raw_mentioned_agent_groups=(tuple(mentions.raw_mentioned_agents),),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tags_owner", [False, True])
async def test_dm_auto_team_with_an_absent_mention(config: Config, *, tags_owner: bool) -> None:
    """A lone absent tag does not block DM auto-team; a tag of the owner still asks for silence."""
    config.agents["absent"] = AgentConfig(display_name="Absent")
    paths = runtime_paths_for(config)
    persist_entity_accounts(config, paths)
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id, _entity_id(config, "research").full_id)
    room.members_synced = True
    owner_id = persisted_owner_matrix_id(paths)
    assert owner_id is not None
    event = _text_event(f"{owner_id} @absent check this" if tags_owner else "@absent check this")
    context = _with_event_mentions(policy, room, event, _context())
    assert context.unjoined_mentioned_agents == [_entity_id(config, "absent")]
    with patch("mindroom.turn_policy.is_dm_room", new=AsyncMock(return_value=True)) as is_dm_room:
        plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    if tags_owner:
        is_dm_room.assert_not_awaited()
        assert plan.kind == "ignore"
    else:
        is_dm_room.assert_awaited_once_with(policy.deps.runtime.client, _ROOM_ID)
        assert plan.kind == "respond"
        assert plan.response_action.kind == "team"
        assert plan.response_action.form_team.intent is TeamIntent.DM_AUTO_TEAM
        assert plan.response_action.form_team.mode is TeamMode.COLLABORATE


@pytest.mark.asyncio
async def test_stopped_reply_keeps_dm_auto_team(config: Config) -> None:
    """A judge stop in a room-mode DM does not turn the team owner's follow-up into a solo reply."""
    config.agents["general"].thread_mode = "room"
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id, _entity_id(config, "research").full_id)
    dispatch = replace(_dispatch(_context(), agent_name="general"), stopped_reply=True)

    with patch("mindroom.turn_policy.is_dm_room", new=AsyncMock(return_value=True)):
        plan = await _plan(policy, room, dispatch)

    assert plan.kind == "respond"
    assert plan.response_action.kind == "team"
    assert plan.response_action.form_team.intent is TeamIntent.DM_AUTO_TEAM


@pytest.mark.asyncio
async def test_dm_room_lookup_is_skipped_when_no_dm_auto_team_can_form(config: Config) -> None:
    """Thread messages and single-responder rooms plan without asking the homeserver about DM status."""
    policy = _policy_for(config, "general")
    general_id = _entity_id(config, "general").full_id
    two_agent_room = _room_with_members(_SENDER, general_id, _entity_id(config, "research").full_id)
    single_agent_room = _room_with_members(_SENDER, general_id)

    with patch("mindroom.turn_policy.is_dm_room", new=AsyncMock(return_value=True)) as is_dm_room:
        thread_plan = await _plan(
            policy,
            two_agent_room,
            _dispatch(_context(thread_id="$thread:localhost"), agent_name="general"),
        )
        single_plan = await _plan(policy, single_agent_room, _dispatch(_context(), agent_name="general"))

    is_dm_room.assert_not_awaited()
    assert thread_plan.kind == "ignore"
    assert single_plan.response_action.kind == "individual"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unauthorized_sender_is_ignored_even_when_mentioned(tmp_path: Path) -> None:
    """A sender outside the per-agent reply allowlist never gets a response."""
    config = bind_runtime_paths(
        with_responder_access(
            Config(agents={"general": AgentConfig(display_name="General")}),
            "general",
            users=["@owner:localhost"],
        ),
        test_runtime_paths(tmp_path),
    )
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id)
    context = _context(mentioned=[_entity_id(config, "general")], am_i_mentioned=True)

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "ignore"


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_another_mindroom_account_needs_a_grant_to_get_a_reply(tmp_path: Path) -> None:
    """Another MindRoom account needs reply access like any other requester."""
    config = bind_runtime_paths(
        with_responder_access(
            Config(
                agents={
                    "general": AgentConfig(display_name="General"),
                    "research": AgentConfig(display_name="Research"),
                },
            ),
            "general",
            users=["@owner:localhost"],
        ),
        test_runtime_paths(tmp_path),
    )
    policy = _policy_for(config, "general")

    assert policy.can_reply_to_sender_in_room(_entity_id(config, "research").full_id, "!room:localhost") is False


@pytest.mark.asyncio
async def test_unavailable_thread_history_skips_with_multiple_responders(config: Config) -> None:
    """Degraded thread policy history must not be treated as an empty thread."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    # A plain non-empty sequence carries no completeness signal, so planning history is unavailable.
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[make_visible_message(sender=_SENDER, body="earlier")],
        full_history=False,
    )
    assert context.planning_thread_history_unavailable

    with capture_logs() as logs:
        plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "ignore"
    assert [entry for entry in logs if "thread history unavailable" in entry["event"]] == [
        {
            "event": "Skipping individual response: thread history unavailable, needs a mention",
            "room_id": room.room_id,
            "thread_id": "$thread:localhost",
            "log_level": "info",
        },
    ]


@pytest.mark.asyncio
async def test_unavailable_thread_history_still_responds_as_single_visible_responder(config: Config) -> None:
    """The only visible responder continues a thread even when policy history degraded."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[make_visible_message(sender=_SENDER, body="earlier")],
        full_history=False,
    )

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.kind == "respond"
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
async def test_active_response_queues_untagged_thread_follow_up(config: Config) -> None:
    """A human follow-up in a thread with an in-flight response enters the queued path."""
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    history = [
        make_visible_message(sender=_SENDER, body="please help"),
        make_visible_message(sender=_entity_id(config, "research").full_id, body="on it"),
    ]
    context = _context(thread_id="$thread:localhost", thread_history=history)

    plan = await _plan(
        policy,
        room,
        _dispatch(context, agent_name="general"),
        has_active_response=True,
    )

    assert plan.kind == "respond"
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
@pytest.mark.parametrize("steward", [ROUTER_AGENT_NAME, "general", "research", None])
async def test_only_the_rooms_steward_routes_an_untagged_message(config: Config, steward: str | None) -> None:
    """One bot per room routes a message that names nobody: its steward, the owner account or a candidate."""
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)

    plans = {
        name: await _plan(_policy_for(config, name, steward=steward), room, _dispatch(_context(), agent_name=name))
        for name in (ROUTER_AGENT_NAME, "general", "research")
    }

    assert {name: plan.kind for name, plan in plans.items()} == {
        name: "route" if name == steward else "ignore" for name in plans
    }


@pytest.mark.asyncio
async def test_a_candidate_steward_answers_by_its_own_rules_before_it_routes(config: Config) -> None:
    """A steward that is a candidate answers its mention and its own thread itself, and routes neither."""
    policy = _policy_for(config, "general", steward="general")
    general_id = _entity_id(config, "general")
    room = _room_with_members(_SENDER, general_id.full_id, _entity_id(config, "research").full_id)
    mention = _context(mentioned=[general_id], am_i_mentioned=True)
    own_thread = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender=_SENDER, body="please help"),
            make_visible_message(sender=general_id.full_id, body="answering"),
        ],
    )
    other_mention = _context(mentioned=[_entity_id(config, "research")])
    other_thread = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender=_SENDER, body="please help"),
            make_visible_message(sender=_entity_id(config, "research").full_id, body="answering"),
        ],
    )

    plans = [
        await _plan(policy, room, _dispatch(context, agent_name="general"))
        for context in (mention, own_thread, other_mention, other_thread)
    ]

    assert [plan.kind for plan in plans] == ["respond", "respond", "ignore", "ignore"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("steward", [ROUTER_AGENT_NAME, "general"])
@pytest.mark.parametrize("router_admits", [True, False])
async def test_router_access_restricts_routing_for_every_steward(
    tmp_path: Path,
    steward: str,
    router_admits: bool,
) -> None:
    """`router.access`, when set, stays a restriction on whose message is routed, whoever the steward is."""
    config = bind_runtime_paths(
        Config(
            agents={
                name: AgentConfig(display_name=name.title(), access=ResponderAccessConfig(users=[_SENDER]))
                for name in ("general", "research")
            },
            router=RouterConfig(
                access=ResponderAccessConfig(
                    users=[_SENDER if router_admits else "@owner:localhost"],
                    current_room_members=False,
                ),
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)

    plan = await _plan(_policy_for(config, steward, steward=steward), room, _dispatch(_context(), agent_name=steward))

    assert plan.kind == ("route" if router_admits else "ignore")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_denied_goal_resume_gets_no_reply_from_steward(config: Config, journal_store: EventJournalStore) -> None:
    """Even a missing goal must not elicit a rejection from a responder that denies this user."""
    config.agents["general"].access = ResponderAccessConfig(users=["@owner:localhost"])
    policy = _policy_for(config, "general", steward="general", journal_store=journal_store)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id)
    dispatch = replace(_dispatch(_context(), agent_name="general"), source_disposition=SourceDisposition.GOAL_RESUME)
    assert (await _plan(policy, room, dispatch)).kind == "ignore"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_steward_only_routes_the_message_of_a_person_it_may_not_answer(tmp_path: Path) -> None:
    """A steward whose own access denies a person routes their message, and never answers or queues it itself."""
    config = bind_runtime_paths(
        Config(
            agents={
                name: AgentConfig(display_name=name.title(), access=ResponderAccessConfig(users=[admitted]))
                for name, admitted in (("general", "@owner:localhost"), ("research", _SENDER), ("writer", _SENDER))
            },
        ),
        test_runtime_paths(tmp_path),
    )
    general_id = _entity_id(config, "general")
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in config.agents))
    steward = _policy_for(config, "general", steward="general")
    bystander = _policy_for(config, "general", steward="research")
    mention = _dispatch(_context(mentioned=[general_id], am_i_mentioned=True), agent_name="general")
    untagged = _dispatch(_context(), agent_name="general")
    in_thread = MessageTarget.resolve(_ROOM_ID, "$thread:localhost", _EVENT_ID)

    assert not steward.can_reply_to_sender_in_room(_SENDER, _ROOM_ID)
    assert steward.routes_for_sender_in_room(_SENDER, _ROOM_ID)
    assert not bystander.routes_for_sender_in_room(_SENDER, _ROOM_ID)
    assert [(await _plan(steward, room, dispatch)).kind for dispatch in (mention, untagged)] == ["ignore", "route"]
    # A message it only routes neither asks its running response to wrap up nor steers it.
    assert steward.not_for_this_agent(room, _text_event("hello agents").source, in_thread, untagged.envelope)


@pytest.mark.asyncio
async def test_router_ignores_untagged_message_with_single_candidate(config: Config) -> None:
    """The router stays out of the way when only one responder candidate exists."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id)

    plan = await _plan(policy, room, _dispatch(_context(), agent_name=ROUTER_AGENT_NAME))

    assert plan.kind == "ignore"


@pytest.mark.asyncio
async def test_a_mention_of_only_the_owner_account_gets_no_answer(config: Config) -> None:
    """The owner account answers nobody, so a message that mentions only it is neither answered nor routed."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    # A tag of the owner account is a tag of someone who is no agent.
    context = replace(_context(), has_non_agent_mentions=True)

    plan = await _plan(policy, room, _dispatch(context, agent_name=ROUTER_AGENT_NAME))

    assert plan.kind == "ignore"
    assert plan.response_action is None


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_owner_reply_access_reads_no_membership_without_router_access(config: Config) -> None:
    """Without `router.access` the owner works on anyone's message and waits for no room's membership row."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)

    assert policy.can_reply_to_sender_in_room(_SENDER, "!never-observed:localhost")


@pytest.mark.asyncio
async def test_router_ignores_thread_with_unavailable_policy_history(config: Config) -> None:
    """Routing is skipped rather than guessed when thread policy history degraded."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[make_visible_message(sender=_SENDER, body="earlier")],
        full_history=False,
    )

    plan = await _plan(policy, room, _dispatch(context, agent_name=ROUTER_AGENT_NAME))

    assert plan.kind == "ignore"


def test_prepared_dispatch_rejects_mismatched_envelope_target() -> None:
    """PreparedDispatch enforces that envelope and dispatch describe the same delivery."""
    target = MessageTarget.resolve(_ROOM_ID, None, _EVENT_ID)
    other_target = MessageTarget.resolve(_ROOM_ID, "$thread:localhost", _EVENT_ID)
    envelope = request_envelope(
        room_id=_ROOM_ID,
        reply_to_event_id=_EVENT_ID,
        target=other_target,
        agent_name="general",
    )

    with pytest.raises(ValueError, match="must match the resolved dispatch target"):
        PreparedDispatch(
            requester_user_id=_SENDER,
            context=_context(),
            target=target,
            correlation_id="corr-test",
            envelope=envelope,
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("scenario", ["explicit", "unmentioned", "router", "thread", "members", "configured_team"])
async def test_planning_preserves_relevant_pending_candidates(config: Config, scenario: str) -> None:
    """Unknown target or competing membership cannot become a completed plan."""
    config.agents["general"].access = ResponderAccessConfig(users=[_SENDER])
    config.agents["research"].access = ResponderAccessConfig(current_room_members=True, members_of_rooms=[])
    config.router.access = ResponderAccessConfig(users=[_SENDER])
    if scenario == "configured_team":
        config = bind_runtime_paths(
            Config.model_validate(
                {
                    **config.model_dump(),
                    "teams": {
                        "crew": {
                            "display_name": "Crew",
                            "role": "Help together",
                            "agents": ["general", "research"],
                            "access": {"current_room_members": True},
                        },
                    },
                },
            ),
            runtime_paths_for(config),
        )
    agent_name = "research" if scenario == "explicit" else "general"
    if scenario == "router":
        agent_name = ROUTER_AGENT_NAME
    elif scenario == "configured_team":
        agent_name = "crew"
    policy = _policy_for(config, agent_name)
    ids = [_entity_id(config, name) for name in [*config.agents, *config.teams]]
    room = _room_with_members(_SENDER, *(value.full_id for value in ids))
    mentioned = []
    if scenario in {"explicit", "configured_team"}:
        mentioned = [_entity_id(config, agent_name)]
    elif scenario == "members":
        mentioned = ids
    history = [make_visible_message(sender=_entity_id(config, "research").full_id, body="Earlier answer")]
    context = _context(
        mentioned=mentioned,
        am_i_mentioned=bool(mentioned),
        thread_id="$root" if scenario == "thread" else None,
        thread_history=history if scenario == "thread" else [],
    )
    with pytest.raises(ReplyMembershipPendingError):
        await _plan(policy, room, _dispatch(context, agent_name=agent_name))


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_explicit_allowed_target_ignores_unrelated_pending_responder(config: Config) -> None:
    """An independent explicit grant needs no unrelated responder's membership."""
    config.agents["general"].access = ResponderAccessConfig(users=[_SENDER])
    config.agents["research"].access = ResponderAccessConfig(current_room_members=True, members_of_rooms=[])
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in config.agents))
    context = _context(mentioned=[_entity_id(config, "general")], am_i_mentioned=True)
    plan = await _plan(_policy_for(config, "general"), room, _dispatch(context, agent_name="general"))
    assert plan.kind == "respond"
    assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("stable_owner", [True, False])
async def test_proven_member_denial_requires_stable_rejection_owner(config: Config, stable_owner: bool) -> None:
    """A real denial rejects despite pending membership only when its owner cannot change."""
    allowed_name, pending_name = ("general", "research") if stable_owner else ("research", "general")
    config.agents[allowed_name].access = ResponderAccessConfig(users=[_SENDER])
    config.agents[pending_name].access = ResponderAccessConfig(current_room_members=True, members_of_rooms=[])
    config = bind_runtime_paths(
        Config.model_validate(
            {
                **config.model_dump(),
                "agents": {
                    **{name: agent.model_dump() for name, agent in config.agents.items()},
                    "secret": {
                        "display_name": "Secret",
                        "access": {"users": [], "current_room_members": False, "members_of_rooms": []},
                    },
                },
            },
        ),
        runtime_paths_for(config),
    )
    ids = [_entity_id(config, name) for name in config.agents]
    room = _room_with_members(_SENDER, *(value.full_id for value in ids))
    context = _context(mentioned=ids, am_i_mentioned=True)
    policy = _policy_for(config, allowed_name)
    if not stable_owner:
        with pytest.raises(ReplyMembershipPendingError):
            await _plan(policy, room, _dispatch(context, agent_name=allowed_name))
        return
    plan = await _plan(policy, room, _dispatch(context, agent_name=allowed_name))
    assert plan.kind == "respond"
    assert plan.response_action.kind == "reject"
    assert "secret" in plan.response_action.rejection_message
    assert pending_name not in plan.response_action.rejection_message


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("agent_name", ["general", ROUTER_AGENT_NAME])
async def test_current_room_grant_preserves_existing_thread_owner(config: Config, agent_name: str) -> None:
    """Room-authorized thread participation must survive a later thread visibility filter."""
    config.agents["general"].access = ResponderAccessConfig(current_room_members=True, members_of_rooms=[])
    config.agents["research"].access = ResponderAccessConfig(users=[_SENDER])
    config.router.access = ResponderAccessConfig(users=[_SENDER])
    policy = _policy_for(config, agent_name)
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in config.agents))
    client = make_matrix_client_mock(user_id=_entity_id(config, agent_name).full_id)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_SENDER, None, None)],
        room_id=room.room_id,
    )
    await refresh_memberships(policy.deps.agent_reply_memberships, config, runtime_paths_for(config), client)
    history = [make_visible_message(sender=_entity_id(config, "general").full_id, body="Earlier answer")]
    context = _context(thread_id="$root", thread_history=history)
    plan = await _plan(policy, room, _dispatch(context, agent_name=agent_name))
    assert plan.kind == ("respond" if agent_name == "general" else "ignore")


@pytest.mark.asyncio
@pytest.mark.parametrize("history_sender", ["@other:localhost", _SENDER])
@pytest.mark.parametrize("active_follow_up", [False, True])
async def test_adaptive_participation_counts_current_sender(
    config: Config,
    history_sender: str,
    active_follow_up: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an actual second human makes an untagged turn adaptive."""
    config.agents["general"].participation = ParticipationConfig()
    room = _room_with_members(_SENDER, "@other:localhost", _entity_id(config, "general").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender=history_sender, body="earlier"),
            make_visible_message(sender=_entity_id(config, "general").full_id, body="answer"),
        ],
    )
    dispatch = _dispatch(context, agent_name="general")
    if active_follow_up:
        dispatch = replace(
            dispatch,
            envelope=replace(dispatch.envelope, dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND),
        )
    snapshots = 0
    original_snapshot = TurnPolicy._responder_availability

    def snapshot(policy: TurnPolicy) -> _ResponderAvailability:
        nonlocal snapshots
        snapshots += 1
        return original_snapshot(policy)

    monkeypatch.setattr(TurnPolicy, "_responder_availability", snapshot)
    plan = await _plan(_policy_for(config, "general"), room, dispatch)
    assert plan.kind == "respond"
    assert (plan.response_action.participation is not None) == (history_sender != _SENDER)
    assert snapshots == 1, "One dispatch must reuse its responder liveness snapshot"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["idle", "active", "backlog"])
async def test_adaptive_participation_existing_thread_agent_decides(config: Config, mode: str) -> None:
    """Every authorized agent already in the thread can decide whether to continue."""
    config.agents["research"].participation = ParticipationConfig()
    room = _room_with_members(_SENDER, "@other:localhost", _entity_id(config, "research").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender="@other:localhost", body="earlier"),
            make_visible_message(sender=_entity_id(config, "research").full_id, body="answer"),
        ],
    )
    dispatch = _dispatch(context, agent_name="research")
    if mode == "backlog":
        dispatch = replace(
            dispatch,
            envelope=replace(dispatch.envelope, dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND),
        )
    plan = await _plan(_policy_for(config, "research"), room, dispatch, has_active_response=mode == "active")
    assert plan.kind == "respond"
    assert plan.response_action.participation is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["agent_mention", "human_mention", "unavailable", "scheduled", "unauthorized", "bot_history"],
)
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_adaptive_participation_exclusions(config: Config, mode: str) -> None:
    """Mention intent, degraded context, and access rules cannot become adaptive turns."""
    config.agents["general"].participation = ParticipationConfig()
    config.bot_accounts = ["@bridge:localhost"]
    with_responder_access(config, "general", users=["@owner:localhost" if mode == "unauthorized" else _SENDER])
    room = _room_with_members(_SENDER, "@other:localhost", _entity_id(config, "general").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(
                sender="@bridge:localhost" if mode == "bot_history" else "@other:localhost",
                body="earlier",
            ),
            make_visible_message(sender=_entity_id(config, "general").full_id, body="answer"),
        ],
        full_history=mode != "unavailable",
    )
    if mode == "agent_mention":
        context = replace(context, mentioned_agents=[_entity_id(config, "general")], am_i_mentioned=True)
    if mode == "human_mention":
        context = replace(context, has_non_agent_mentions=True)
    if mode == "unavailable":
        context = replace(context, requires_model_history_refresh=True)
    dispatch = _dispatch(context, agent_name="general")
    if mode == "scheduled":
        dispatch = replace(
            dispatch,
            envelope=replace(
                dispatch.envelope,
                origin=replace(
                    dispatch.envelope.origin,
                    intent=TurnIntent.SCHEDULED_FIRE,
                ),
            ),
        )
    plan = await _plan(_policy_for(config, "general"), room, dispatch)
    assert plan.response_action is None or plan.response_action.participation is None
    if mode in {"unauthorized", "human_mention"}:
        assert plan.kind == "ignore"
    if mode == "agent_mention":
        assert plan.kind == "respond"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["idle", "active", "backlog"])
@pytest.mark.parametrize("thread_agent", [None, "research"])
async def test_adaptive_participation_never_recruits_room_agents(
    config: Config,
    mode: str,
    thread_agent: str | None,
) -> None:
    """Agent opt-in must not let a nonparticipant join even through an active queue."""
    config.agents["general"].participation = ParticipationConfig()
    room = _room_with_members(
        _SENDER,
        "@other:localhost",
        *(_entity_id(config, name).full_id for name in config.agents),
    )
    history = [make_visible_message(sender="@other:localhost", body="earlier")]
    if thread_agent:
        history.append(make_visible_message(sender=_entity_id(config, thread_agent).full_id, body="answer"))
    context = _context(thread_id="$thread:localhost", thread_history=history)
    dispatch = _dispatch(context, agent_name="general")
    if mode == "backlog":
        dispatch = replace(
            dispatch,
            envelope=replace(dispatch.envelope, dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND),
        )
    policy = _policy_for(config, "general")
    plan = await _plan(policy, room, dispatch, has_active_response=mode == "active")
    assert plan.kind == "ignore"
    assert policy.adaptive_participation(context=context, room=room, requester_user_id=_SENDER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_participation_only_checks_existing_agents_in_fifty_agent_room(config: Config, enabled: bool) -> None:
    """Two thread agents may judge; the other 48 room agents and router stay out."""
    config.agents.update({f"idle_{index}": AgentConfig(display_name=f"Idle {index}") for index in range(48)})
    config = bind_runtime_paths(config, runtime_paths_for(config))
    if enabled:
        for agent in config.agents.values():
            agent.participation = ParticipationConfig()
    room = _room_with_members(
        _SENDER,
        "@other:localhost",
        *(_entity_id(config, name).full_id for name in config.agents),
    )
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender="@other:localhost", body="earlier"),
            make_visible_message(sender=_SENDER, body="my earlier question"),
            make_visible_message(sender=_entity_id(config, "general").full_id, body="first answer"),
            make_visible_message(sender=_entity_id(config, "research").full_id, body="second answer"),
        ],
    )
    for name in (*config.agents, ROUTER_AGENT_NAME):
        policy = _policy_for(config, name)
        plan = await _plan(policy, room, _dispatch(context, agent_name=name))
        selected = policy.adaptive_participation(context=context, room=room, requester_user_id=_SENDER)
        if enabled and name in {"general", "research"}:
            assert plan.kind == "respond", name
            assert plan.response_action.participation is not None, name
            assert selected is not None, name
        else:
            assert plan.kind == "ignore", name
            assert selected is None, name


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["general", "research", ROUTER_AGENT_NAME])
@pytest.mark.parametrize("room_id", ["!ad-hoc:localhost", "!another:localhost"])
async def test_participation_follows_only_opted_in_agent(
    config: Config,
    agent_name: str,
    room_id: str,
) -> None:
    """An agent's opt-in works in ad hoc rooms without enabling its peers."""
    config.agents["general"].participation = ParticipationConfig(instructions="Only add useful context.")
    assert all(not agent.rooms for agent in config.agents.values())
    assert not config.rooms
    room = _room_with_members(
        _SENDER,
        "@other:localhost",
        *(_entity_id(config, name).full_id for name in config.agents),
        room_id=room_id,
    )
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender="@other:localhost", body="earlier"),
            make_visible_message(sender=_entity_id(config, "general").full_id, body="first answer"),
            make_visible_message(sender=_entity_id(config, "research").full_id, body="second answer"),
        ],
    )
    policy = _policy_for(config, agent_name)
    plan = await _plan(policy, room, _dispatch(context, agent_name=agent_name, room_id=room_id))
    selected = policy.adaptive_participation(context=context, room=room, requester_user_id=_SENDER)
    if agent_name == "general":
        assert plan.kind == "respond"
        assert plan.response_action.participation == config.agents["general"].participation
        assert selected == config.agents["general"].participation
    else:
        assert plan.kind == "ignore"
        assert selected is None


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_router_does_not_recruit_when_current_sender_is_second_human(config: Config, enabled: bool) -> None:
    """The current human counts even before their message appears in thread history."""
    for name in config.agents:
        config.agents[name].participation = ParticipationConfig() if enabled else None
        config.agents[name].access = ResponderAccessConfig(users=[_SENDER])
    config.router.access = ResponderAccessConfig(users=[_SENDER])
    room = _room_with_members(
        _SENDER,
        "@other:localhost",
        *(_entity_id(config, name).full_id for name in config.agents),
    )
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[make_visible_message(sender="@other:localhost", body="earlier")],
    )
    for name in (*config.agents, ROUTER_AGENT_NAME):
        plan = await _plan(_policy_for(config, name), room, _dispatch(context, agent_name=name))
        assert plan.kind == "ignore", name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mentioned", "ignored"),
    [("general", True), (ROUTER_AGENT_NAME, True), (None, False)],
)
async def test_owner_routes_only_a_message_that_mentions_nobody(
    config: Config,
    mentioned: str | None,
    ignored: bool,
) -> None:
    """The owner account's plan ignores a message that mentions anyone and routes one that mentions nobody."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    mentioned_ids = [] if mentioned is None else [_entity_id(config, mentioned)]

    plan = await _plan(policy, room, _dispatch(_context(mentioned=mentioned_ids), agent_name=ROUTER_AGENT_NAME))
    assert plan.kind == ("ignore" if ignored else "route")


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False])
async def test_owner_leaves_a_thread_to_the_responders_it_names(config: Config, owned: bool) -> None:
    """The owner account's plan ignores an unmentioned message in a thread whose history names its responders."""
    policy = _policy_for(config, ROUTER_AGENT_NAME)
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, _entity_id(config, "research").full_id)
    history = [make_visible_message(sender=_SENDER, body="please help")]
    if owned:
        history.append(make_visible_message(sender=_entity_id(config, "general").full_id, body="answering"))

    plan = await _plan(
        policy,
        room,
        _dispatch(_context(thread_id="$thread:localhost", thread_history=history), agent_name=ROUTER_AGENT_NAME),
    )
    assert (plan.kind == "ignore") is owned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_mode", "thread_id", "entity", "expected"),
    [
        ("auto", None, "research", "respond"),
        ("auto", "$active", "research", "respond"),
        ("mentions", None, "research", "ignore"),
        ("mentions", None, "research+dev", "ignore"),
        ("mentions", "$active", "research", "respond"),
        ("auto", None, "panel", "respond"),
    ],
)
async def test_an_absent_mention_follows_the_rooms_ordinary_reply_rules(
    config: Config,
    reply_mode: RoomReplyMode,
    thread_id: str | None,
    entity: str,
    expected: str,
) -> None:
    """An absent agent or configured team neither blocks the only responder nor opens a mentions-only room."""
    config.rooms[_ROOM_ID] = RoomConfig(reply_mode=reply_mode)
    config.agents["dev"] = AgentConfig(display_name="Dev")
    config.teams["panel"] = TeamConfig(display_name="Panel", role="Review", agents=["research"])
    persist_entity_accounts(config, runtime_paths_for(config))
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id)
    room.members_synced = True
    names = entity.split("+")
    event = _text_event("What about " + " ".join(f"@{name}" for name in names) + "?")
    context = _with_event_mentions(policy, room, event, _context(thread_id=thread_id))
    assert context.unjoined_mentioned_agents == [_entity_id(config, name) for name in names]
    dispatch = _dispatch(context, agent_name="general")

    assert policy.not_for_this_agent(room, event.source, dispatch.target, dispatch.envelope) == (expected == "ignore")
    plan = await policy.plan_turn(room, dispatch, has_active_response_for_target=lambda _target: thread_id is not None)
    assert plan.kind == expected
    if plan.kind == "respond":
        assert plan.response_action is not None
        assert plan.response_action.kind == "individual"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("case", ["timeline", "managed", "degraded-thread", "adaptive-thread", "hidden", "unknown"])
@pytest.mark.parametrize("stopped_reply", [False, True], ids=["normal", "stopped-reply"])
async def test_off_room_team_requests_reject_once_without_disclosing_hidden_agents(
    config: Config,
    case: str,
    stopped_reply: bool,
) -> None:
    """Two distinct visible tags remain strict; tagging a hidden agent behaves like an unrecognized ID."""
    config.rooms["grant"] = RoomConfig()
    for name in ("backup", "dev", "hidden"):
        config.agents[name] = AgentConfig(display_name=name)
    for name in ("general", "backup", "dev", "research", ROUTER_AGENT_NAME):
        with_responder_access(config, name, users=[_SENDER])
    with_responder_access(config, "hidden", current_room_members=True)
    persist_entity_accounts(config, runtime_paths_for(config))
    index = await membership_index(config, {"grant": {_SENDER}})
    room = _room_with_members(
        _SENDER,
        *(_entity_id(config, name).full_id for name in ("general", "backup")),
        room_id="!grant:example.com",
    )
    room.members_synced = True
    if case == "managed":
        for name in ("general", "backup", "dev", "research"):
            config.agents[name].rooms = [room.room_id]
    assert index.is_current_room_member(_SENDER, room.room_id, config, runtime_paths_for(config))
    rejects = case not in {"hidden", "unknown"}
    mention_names = ["research", "dev", "hidden"] if rejects else ["research", case, "research"]
    event = _text_event("Compare the results")
    event.source["content"]["m.mentions"] = {
        "user_ids": [
            _entity_id(config, name).full_id if name != "unknown" else "@unknown:localhost" for name in mention_names
        ],
    }
    threaded = case.endswith("-thread")
    if case == "adaptive-thread":
        config.agents["backup"].participation = ParticipationConfig()
    history = [
        make_visible_message(sender="@other:localhost", body="An earlier question", room_id=room.room_id),
        make_visible_message(sender=_entity_id(config, "backup").full_id, body="Earlier answer", room_id=room.room_id),
    ]

    for name in ("backup", "general", ROUTER_AGENT_NAME):
        policy = _policy_for(config, name)
        policy = replace(policy, deps=replace(policy.deps, agent_reply_memberships=index))
        context = _with_event_mentions(
            policy,
            room,
            event,
            _context(
                thread_id="$thread" if threaded else None,
                thread_history=history if threaded else None,
                full_history=case != "degraded-thread",
            ),
        )
        if case == "adaptive-thread" and name == "backup":
            assert policy.adaptive_participation(context=context, room=room, requester_user_id=_SENDER) is None
        dispatch = replace(
            _dispatch(context, agent_name=name, room_id=room.room_id),
            stopped_reply=stopped_reply and name == "backup",
        )
        if name != ROUTER_AGENT_NAME:
            assert policy.not_for_this_agent(room, event.source, dispatch.target, dispatch.envelope) == (
                rejects and name != "backup"
            )
        plan = await policy.plan_turn(room, dispatch, has_active_response_for_target=lambda _target: threaded)
        if rejects and name == "backup":
            assert plan.kind == "respond"
            action = plan.response_action
            assert action is not None
            assert action.kind == "reject"
            assert action.form_team is not None
            assert action.form_team.requested_members == [_entity_id(config, tag) for tag in ("research", "dev")]
            assert action.rejection_message is not None
            assert "hidden" not in action.rejection_message
        else:
            assert plan.kind == ("route" if not rejects and name == ROUTER_AGENT_NAME else "ignore")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_off_room_team_request_can_find_its_fallback_after_admission(config: Config) -> None:
    """Two visible off-room tags can leave a shared rejection to a responder missing from the partial roster."""
    config.agents["dev"] = AgentConfig(display_name="Dev")
    for name in ("general", "research", "dev"):
        with_responder_access(config, name, users=[_SENDER])
    persist_entity_accounts(config, runtime_paths_for(config))
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER)
    event = _text_event("@research @dev compare these")
    mentions = analyze_message_mentions(
        event.source,
        policy.deps.matrix_id,
        config,
        runtime_paths_for(config),
        room=room,
    )
    assert mentions.direct_addressing() is False
    assert policy.response_role_at_admission(room, event.source, _SENDER) is None

    client = policy.deps.runtime.client
    assert client is not None
    client.joined_members.return_value = joined_members_response(room.room_id, _SENDER, policy.deps.matrix_id.full_id)
    assert await ensure_room_membership_synced(client, room, sender_id=_SENDER)
    assert policy.response_role_at_admission(room, event.source, _SENDER) is ResponseRole.CANDIDATE
    context = _with_event_mentions(policy, room, event, _context())
    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))
    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert not plan.response_action.independent_response


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("explicit_team", [False, True], ids=["unmentioned", "explicit-team"])
@pytest.mark.parametrize("wait_started", [False, True], ids=["first-check", "expired-check"])
async def test_schedule_admission_leaves_join_grace_to_ingress(
    config: Config,
    *,
    explicit_team: bool,
    wait_started: bool,
) -> None:
    """A schedule copy observed separately from dispatch neither starts nor clears the ingress wait."""
    config.rooms["grant"] = RoomConfig()
    name = "general"
    if explicit_team:
        name = "panel"
        config.teams[name] = TeamConfig(display_name="Panel", role="Review", agents=["general", "research"])
        for agent_name in ("general", "research"):
            with_responder_access(config, agent_name, users=[_SENDER])
        persist_entity_accounts(config, runtime_paths_for(config))
    with_responder_access(config, name, current_room_members=True)
    now = [1_000.0]
    index = await membership_index(config, {"grant": set()}, clock=lambda: now[0])
    policy = _policy_for(config, name)
    policy = replace(policy, deps=replace(policy.deps, agent_reply_memberships=index))
    room_id = "!grant:example.com"
    responder = policy.deps.matrix_id.full_id
    joined = _room_with_members(_SENDER, responder, room_id=room_id)
    missing = _room_with_members(responder, room_id=room_id)
    joined.members_synced = missing.members_synced = True
    event = _text_event("@panel @general @research review the schedule" if explicit_team else "Review the schedule")

    if wait_started:
        with pytest.raises(ReplyMembershipPendingError):
            policy.can_reply_to_sender_in_room(_SENDER, room_id, observed_room=joined)
        now[0] += 16.0
        policy.response_role_at_admission(missing, event.source, _SENDER, turn_replay_released=True)
        assert not policy.can_reply_to_sender_in_room(_SENDER, room_id, observed_room=joined)

    with capture_logs() as logs:
        assert policy.response_role_at_admission(joined, event.source, _SENDER, turn_replay_released=True) is None

    if not wait_started:
        now[0] += 16.0  # The schedule's message can stay queued past the ingress grace.
        with pytest.raises(ReplyMembershipPendingError):
            policy.can_reply_to_sender_in_room(_SENDER, room_id, observed_room=joined)
    assert not any(entry["event"] == "reply_authorization_awaits_observer_join" for entry in logs)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unlisted_mention_rejection_does_not_advertise_an_absent_room_candidate(config: Config) -> None:
    """A current-room grant must not let an unjoined listed agent into a joined-but-unlisted agent's notice."""
    config.rooms["grant"] = RoomConfig()
    room_id = "!grant:example.com"
    config.agents["research"].rooms = [room_id]
    with_responder_access(config, "general", users=[_SENDER])
    with_responder_access(config, "research", current_room_members=True)
    index = await membership_index(config, {"grant": {_SENDER}})
    room = _room_with_members(_SENDER, _entity_id(config, "general").full_id, room_id=room_id)
    room.members_synced = True
    assert index.is_current_room_member(_SENDER, room_id, config, runtime_paths_for(config))
    policy = _policy_for(config, "general")
    policy = replace(policy, deps=replace(policy.deps, agent_reply_memberships=index))
    event = _text_event("@general @research can you help?")
    context = _with_event_mentions(policy, room, event, _context())

    plan = await policy.plan_turn(
        room,
        _dispatch(context, agent_name="general", room_id=room_id),
        has_active_response_for_target=lambda _: False,
    )

    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert plan.response_action.rejection_message is not None
    assert "I'm not one of its agents" in plan.response_action.rejection_message
    assert "Research" not in plan.response_action.rejection_message


@pytest.mark.asyncio
@pytest.mark.parametrize("joined", [False, True])
async def test_only_joined_unlisted_team_members_get_the_managed_room_notice(config: Config, *, joined: bool) -> None:
    """An invited member gets a normal rejection; a joined but unlisted member gets the room-rule explanation."""
    config.agents["general"].rooms = [_ROOM_ID]
    policy = _policy_for(config, "general")
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id)
    room.add_member(_entity_id(config, "research").full_id, None, None, invited=not joined)
    room.members_synced = True
    context = _with_event_mentions(policy, room, _text_event("@general @research compare these"), _context())

    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))

    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert plan.response_action.rejection_message is not None
    assert ("Research isn't one of its agents" in plan.response_action.rejection_message) is joined


@pytest.mark.asyncio
async def test_desktop_command_mentions_take_precedence_over_its_private_room(
    config: Config,
    journal_store: EventJournalStore,
) -> None:
    """A command for absent Research must not disconnect General's paired Desktop."""
    config.matrix_sync.mode = "classic"
    config.defaults.desktop_pairing = "self_service"
    policy = _policy_for(config, "general", journal_store=journal_store)
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id)
    room.members_synced = True
    cases = (
        ("disconnect confirm", ["research"]),
        ("status", []),
        ("status", ["general"]),
        ("status", ["general", "general"]),
    )
    for index, (args, names) in enumerate(cases):
        event_id = f"$command-{index}"
        command = command_parser.parse(f"!desktop {args}")
        assert command is not None
        targets = [_entity_id(config, name) for name in names]
        assert await policy.aims_command_at_me(room, _SENDER, command, targets, source_event_id=event_id) == (
            names != ["research"]
        )
        assert await journal_store.room_event_owner(room.room_id, event_id, "command") == (
            None if names == ["research"] else policy.deps.matrix_id.full_id
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("listed", [False, True])
async def test_managed_room_resume_requires_a_listed_owner(
    config: Config,
    journal_store: EventJournalStore,
    *,
    listed: bool,
) -> None:
    """Joining the room and retaining a paused goal cannot bypass a room's responder list."""
    config.agents["research"].rooms = [_ROOM_ID]
    if listed:
        config.agents["general"].rooms = [_ROOM_ID]
    policy = _policy_for(config, "general", journal_store=journal_store)
    room = _room_with_members(_SENDER, policy.deps.matrix_id.full_id, _entity_id(config, "research").full_id)
    dispatch = replace(_dispatch(_context(), agent_name="general"), source_disposition=SourceDisposition.GOAL_RESUME)
    goal = await journal_store.goals.start(
        room.room_id,
        dispatch.target.resolved_thread_id,
        owner_entity="general",
        owner_entity_kind="agent",
        requester_id=_SENDER,
        objective="watch",
        invocation="original",
        reply_id="original",
    )
    assert goal
    assert await journal_store.goals.change(goal, "pause", "user_paused")
    assert (await _plan(policy, room, dispatch)).kind == ("respond" if listed else "ignore")


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [False, True])
async def test_unmentioned_resume_addresses_goal_owner_not_thread_responder(
    config: Config,
    journal_store: EventJournalStore,
    *,
    waiting: bool,
) -> None:
    """Research owns the goal even though only General has answered in the thread."""
    general = _entity_id(config, "general").full_id
    room = _room_with_members(_SENDER, general, _entity_id(config, "research").full_id)
    context = _context(
        thread_id="$thread:localhost",
        thread_history=[
            make_visible_message(sender=_SENDER, body="hello"),
            make_visible_message(sender=general, body="hi"),
        ],
    )
    goal = await journal_store.goals.start(
        room.room_id,
        context.thread_id,
        owner_entity="research",
        owner_entity_kind="agent",
        requester_id=_SENDER,
        objective="watch",
        invocation="original",
        reply_id="original",
    )
    assert goal
    if waiting:
        assert await journal_store.goals.change(goal, "wait", "pending")
    for name in ("general", "research", ROUTER_AGENT_NAME):
        policy = _policy_for(config, name, journal_store=journal_store)
        ordinary = await _plan(policy, room, _dispatch(context, agent_name=name))
        assert ordinary.kind == ("respond" if name == "general" else "ignore")
        dispatch = replace(_dispatch(context, agent_name=name), source_disposition=SourceDisposition.GOAL_RESUME)
        assert (await _plan(policy, room, dispatch)).kind == ("respond" if name == "research" else "ignore")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("member_available", [True, False])
async def test_configured_team_rejection_does_not_cover_a_shared_request(
    config: Config,
    journal_store: EventJournalStore,
    member_available: bool,
) -> None:
    """A shared answer covers the healthy team, but not a separately selected rejection."""
    config.agents["editor"] = AgentConfig(display_name="Editor")
    config.teams["panel"] = TeamConfig(display_name="Panel", role="Review", agents=["general", "research", "editor"])
    for name in ("general", "research", "panel"):
        with_responder_access(config, name, users=[_SENDER])
    persist_entity_accounts(config, runtime_paths_for(config))
    policy = _policy_for(config, "panel", journal_store=journal_store)
    unavailable = cast("ReadyRuntime", policy.deps.runtime.orchestrator).unavailable
    if not member_available:
        unavailable.add("editor")
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in ("general", "research", "panel")))
    room.members_synced = True
    event = _text_event("@general @research @panel please review")
    context = _with_event_mentions(policy, room, event, _context())
    dispatch = _dispatch(context, agent_name="panel")
    role = policy.response_role_at_admission(room, event.source, _SENDER)
    assert role is ResponseRole.CANDIDATE

    lead_id = journal_principal_id("general", _entity_id(config, "general").full_id)
    panel_id = journal_principal_id("panel", policy.deps.matrix_id.full_id)
    panel = journal_store.principal(panel_id)
    wake, _ = journal_message(event.event_id, room_id=room.room_id, sender=_SENDER)
    wake = replace(wake, work_key="daily", response_role=role)
    await panel.admit(wake)
    await journal_store.principal(lead_id).admit(replace(wake, response_role=ResponseRole.SELECTED_SHARED))
    await journal_store.backend.write(
        lambda tx: journal_rows.settle_many(tx, lead_id, (event.event_id,), covered=frozenset({event.event_id})),
    )

    async def outstanding() -> bool:
        return await journal_store.has_outstanding_response(
            room_id=room.room_id,
            work_key="daily",
            principal_ids=(lead_id, panel_id),
            owner_sender=_SENDER,
        )

    assert await panel.is_pending(event.event_id)
    assert not await outstanding()
    if member_available:
        assert (await _plan(policy, room, dispatch)).kind == "ignore"
        unavailable.add("editor")
        assert not await outstanding()
    plan = await _plan(policy, room, dispatch)
    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert plan.response_action.independent_response
    assert not await outstanding()
    turn_store = TurnStore(
        TurnStoreDeps(
            turn_records=journal_store.turn_records("panel"),
            principal_id=panel_id,
            legacy_responses_file=None,
            state_writer=MagicMock(),
            tool_runtime=MagicMock(),
            retry_dispatch_sources=MagicMock(),
        ),
    )
    assert await turn_store.record_pending_turn(
        TurnRecord.create((event.event_id,), completed=False, conversation_target=dispatch.target),
        independent_schedule_response=plan.response_action.independent_response,
    )
    assert await outstanding()
    await panel.settle(event.event_id)
    assert not await outstanding()


@pytest.mark.asyncio
async def test_a_named_agent_and_a_team_can_owe_separate_answers(config: Config) -> None:
    """Direct mentions that do not form an ad hoc team can select more than one answer."""
    config.teams["panel"] = TeamConfig(display_name="Panel", role="Review", agents=["general", "research"])
    persist_entity_accounts(config, runtime_paths_for(config))
    names = ("general", "panel")
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in names))
    event = _text_event("@general @panel please review separately")
    for name in names:
        policy = _policy_for(config, name)
        context = _with_event_mentions(policy, room, event, _context())
        assert policy.response_role_at_admission(room, event.source, _SENDER) is ResponseRole.INDEPENDENT
        plan = await _plan(policy, room, _dispatch(context, agent_name=name))
        assert plan.response_action is not None
        assert policy.effective_response_action(plan.response_action).independent_response


@pytest.mark.asyncio
async def test_an_unlisted_agent_owes_a_separate_rejection_for_multiple_direct_requests(config: Config) -> None:
    """A room-boundary rejection is not the shared answer to a separately named entity's request."""
    config.agents["research"].rooms = [_ROOM_ID]
    config.teams["panel"] = TeamConfig(display_name="Panel", role="Review", agents=["general", "research"])
    persist_entity_accounts(config, runtime_paths_for(config))
    room = _room_with_members(_SENDER, *(_entity_id(config, name).full_id for name in ("general", "research", "panel")))
    policy = _policy_for(config, "general")
    event = _text_event("@general @panel please review separately")
    context = _with_event_mentions(policy, room, event, _context())
    assert policy.response_role_at_admission(room, event.source, _SENDER) is ResponseRole.INDEPENDENT
    plan = await _plan(policy, room, _dispatch(context, agent_name="general"))
    assert plan.response_action is not None
    assert plan.response_action.kind == "reject"
    assert plan.response_action.independent_response
