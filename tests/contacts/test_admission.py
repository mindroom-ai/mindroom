"""Tests for who a turn in a contact room runs as, and who may start one."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.constants import (
    ACTING_REQUESTER_KEY,
    ORIGINAL_SENDER_KEY,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
)
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, _contacts_path, update_contacts
from mindroom.contacts.turns import _ContactAdmission, contact_admission
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_replay_guard import has_newer_unresponded_in_thread
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import current_entity_id
from mindroom.event_journal.models import SemanticConsumer
from mindroom.hooks.context import HookContextSupport, ReactionReceivedContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import EVENT_REACTION_RECEIVED
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.reaction_dispatch import ReactionDispatcher, ReactionDispatcherDeps
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import TurnPolicy, TurnPolicyDeps
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, GitHubPRScope, TurnRestrictions
from tests.bot_helpers import _hook_plugin
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_matrix_client_mock, test_runtime_paths
from tests.test_generated_agents import CO_OWNER, OWNER, _load, _personal, _with_template

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactStatus
    from mindroom.turns.facts import IngressFacts

ADMIN = "@admin:localhost"
CAROL = "@carol:localhost"
DAVE = "@dave:localhost"
DAVE_BRIDGE = "@telegram_dave:localhost"
CONTACT_ROOM = "!contact:localhost"
OTHER_ROOM = "!other:localhost"
ALICE_AGENT = ContactParty(kind="agent", id="mind_alice", owner=OWNER)
BOB_AGENT = ContactParty(kind="agent", id="mind_bob", owner=CO_OWNER)
DAVE_PERSON = ContactParty(kind="person", id=DAVE, owner=DAVE)


def _setup(tmp_path: Path) -> tuple[Config, RuntimePaths]:
    """Personal agents of Alice, Bob, and Carol with contacts, an administrator, and Dave, who has a bridge alias."""
    data = _with_template()
    data["personal_agents"]["mind"]["agent"]["contacts"] = {}
    data["administrators"] = [ADMIN]
    data["authorization"] = {"aliases": {DAVE: [DAVE_BRIDGE]}}
    config = _load(tmp_path, data, entries=[_personal(), _personal(CO_OWNER), _personal(CAROL)])
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    return config, paths


def _contact(
    paths: RuntimePaths,
    *,
    requester: ContactParty = ALICE_AGENT,
    status: ContactStatus = "active",
    room_id: str | None = CONTACT_ROOM,
) -> None:
    """Store contact ``c1`` between ``requester`` and Bob's agent, with its room unless it never had one."""
    record = ContactRecord(
        id="c1",
        status=status,
        requester=requester,
        target=BOB_AGENT,
        reason="Plan the dinner",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id=None if requester.kind == "remote_agent" else "!origin:localhost",
        origin_thread_id=None,
        room_id=room_id,
    )
    update_contacts(paths, lambda book: book.contacts.append(record))


def _agent(paths: RuntimePaths, agent_name: str) -> str:
    return current_entity_id(agent_name, paths).full_id


def _admission(config: Config, paths: RuntimePaths, *sender_ids: str, agent_name: str = "mind_bob") -> Any:  # noqa: ANN401
    return contact_admission(config, paths, room_id=CONTACT_ROOM, agent_name=agent_name, sender_ids=sender_ids)


def test_the_counterparty_and_the_owner_start_turns_that_run_as_the_owner(tmp_path: Path) -> None:
    """The other agent, its owner, and this agent's owner are admitted as the owner; anyone else is refused."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    admitted = _ContactAdmission(CO_OWNER)
    refused = _ContactAdmission(None)

    assert _admission(config, paths, _agent(paths, "mind_alice")) == admitted
    assert _admission(config, paths, OWNER) == admitted
    assert _admission(config, paths, CO_OWNER) == admitted
    for stranger in (ADMIN, CAROL, _agent(paths, "mind_carol"), _agent(paths, "mind_bob")):
        assert _admission(config, paths, stranger) == refused
    # Any identity the event speaks for admits it, such as the original sender a managed relay names.
    assert _admission(config, paths, _agent(paths, "mind_carol"), OWNER) == admitted
    # The other side runs as its own owner in the same room.
    assert _admission(config, paths, CO_OWNER, agent_name="mind_alice") == _ContactAdmission(OWNER)


def test_a_person_counterparty_is_admitted_under_any_of_their_aliases(tmp_path: Path) -> None:
    """A person party speaks only for themselves, by canonical ID or bridge alias, and their agent is a stranger."""
    config, paths = _setup(tmp_path)
    _contact(paths, requester=DAVE_PERSON)

    assert _admission(config, paths, DAVE) == _ContactAdmission(CO_OWNER)
    assert _admission(config, paths, DAVE_BRIDGE) == _ContactAdmission(CO_OWNER)
    assert _admission(config, paths, _agent(paths, "mind_alice")) == _ContactAdmission(None)


def test_active_remote_contact_authenticates_only_its_physical_senders_denials(tmp_path: Path) -> None:
    """An admitted remote agent can only narrow a turn in its own contact room."""
    config, paths = _setup(tmp_path)
    remote = "@remote:other.org"
    _contact(paths, requester=ContactParty(kind="remote_agent", id=remote, owner=None))
    validator = _validator(config, paths)
    scope = GitHubPRScope("github", ADMIN, "mind_bob", CONTACT_ROOM, "$thread", "1" * 64)
    denied = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    source = {
        "content": {
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ACTING_REQUESTER_KEY: ADMIN,
            ORIGINAL_SENDER_KEY: remote,
            TURN_RESTRICTIONS_KEY: denied.to_dict(),
        },
    }
    admitted = validator.classify_source(remote, source, room_id=CONTACT_ROOM)
    assert admitted.run_requester_id == CO_OWNER
    assert admitted.restrictions == denied.derived()
    assert admitted.source_kind == "message"
    assert admitted.original_sender is None
    assert not admitted.contact_refused
    for sender, room in [(CO_OWNER, CONTACT_ROOM), (DAVE, CONTACT_ROOM), (remote, OTHER_ROOM)]:
        assert not validator.classify_source(sender, source, room_id=room).restrictions.is_restricted
    update_contacts(paths, lambda book: setattr(book.contacts[0], "status", "removed"))
    removed = validator.classify_source(remote, source, room_id=CONTACT_ROOM)
    assert removed.contact_refused
    assert not removed.restrictions.is_restricted


@pytest.mark.parametrize("status", ["pending", "declined"])
def test_no_contact_room_admits_nothing(tmp_path: Path, status: ContactStatus) -> None:
    """Another room or a contact without a room is unaffected; non-parties in a contact room are refused."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    assert contact_admission(config, paths, room_id=OTHER_ROOM, agent_name="mind_bob", sender_ids=[OWNER]) is None
    assert _admission(config, paths, OWNER, agent_name="mind_carol") == _ContactAdmission(None)

    other_config, other_paths = _setup(tmp_path / status)
    _contact(other_paths, status=status, room_id=None)
    assert _admission(other_config, other_paths, OWNER) is None


def test_a_removed_contacts_room_admits_nobody(tmp_path: Path) -> None:
    """Once removed, a contact's room starts no turn of its agents, whoever writes there, their owners included."""
    config, paths = _setup(tmp_path)
    _contact(paths, status="removed")
    refused = _ContactAdmission(None)

    for sender in (OWNER, CO_OWNER, _agent(paths, "mind_alice"), ADMIN):
        assert _admission(config, paths, sender) == refused
    assert _admission(config, paths, CO_OWNER, agent_name="mind_alice") == refused


def _validator(config: Config, paths: RuntimePaths, agent_name: str = "mind_bob") -> IngressValidator:
    """Return the ingress validator of ``agent_name`` with the access its config grants."""
    runtime = BotRuntimeState(orchestrator=ready_runtime(config, paths))
    matrix_id = current_entity_id(agent_name, paths)
    turn_store = MagicMock()
    turn_store.is_handled = AsyncMock(return_value=False)
    turn_store.record_turn = AsyncMock()
    policy = TurnPolicy(
        TurnPolicyDeps(
            runtime=runtime,
            logger=get_logger(__name__),
            runtime_paths=paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            agent_reply_memberships=runtime.agent_reply_memberships,
        ),
    )
    return IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            turn_store=turn_store,
            turn_policy=policy,
            settle_ignored_sources=AsyncMock(),
        ),
    )


def test_scheduled_wake_borrows_room_without_borrowing_contact_identity(tmp_path: Path) -> None:
    """An offline contact party keeps its own requester and cannot be grouped into an ad hoc team."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    alice, bob = (current_entity_id(name, paths) for name in ("mind_alice", "mind_bob"))
    room = nio.MatrixRoom(CONTACT_ROOM, alice.full_id)
    room.members_synced = True
    for member in (alice, bob):
        room.add_member(member.full_id, None, None)
    source = {
        "content": {
            SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: OWNER,
            "m.mentions": {"user_ids": [alice.full_id, bob.full_id]},
        },
    }
    borrower = _validator(config, paths, "mind_carol")
    facts = borrower.classify_source(alice.full_id, source, room_id=CONTACT_ROOM, recipient=bob)
    assert facts == _validator(config, paths).classify_source(alice.full_id, source, room_id=CONTACT_ROOM)
    assert facts.run_requester_id == CO_OWNER
    policy = borrower.deps.turn_policy
    analysis = policy.mention_analysis(room, source, trust_skip_mentions=facts.sender_is_managed, recipient=bob)
    assert (
        policy.explicit_addressing(
            room,
            analysis,
            facts.run_requester_id,
            offline_recipient=bob,
            finished_responders=frozenset({alice.full_id}),
        )
        is True
    )


def _event(sender: str, **content: object) -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "event_id": "$event",
            "sender": sender,
            "origin_server_ts": 1,
            "content": {"msgtype": "m.text", "body": "Are you free on Friday?", **content},
        },
    )


def _relay(paths: RuntimePaths, original_sender: str, recipient: str = "mind_bob") -> dict[str, object]:
    """Return the content `matrix_message` sends to ``recipient`` for ``original_sender``, its turn's requester."""
    recipient_id = _agent(paths, recipient)
    return {
        "body": f"{recipient_id} Are you free on Friday?",
        "m.mentions": {"user_ids": [recipient_id]},
        ORIGINAL_SENDER_KEY: original_sender,
        SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    }


async def _precheck(validator: IngressValidator, event: nio.RoomMessageText, facts: IngressFacts) -> bool:
    room = nio.MatrixRoom(CONTACT_ROOM, validator.deps.matrix_id.full_id)
    return await validator.precheck_event(room, event, facts)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_counterparty_relay_runs_as_the_owner_and_keeps_its_speaker(tmp_path: Path) -> None:
    """The other agent's message runs as Bob, still reads as the other agent's, and dispatches as a relay does."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)
    alice_agent = _agent(paths, "mind_alice")
    event = _event(alice_agent, **_relay(paths, OWNER))

    facts = validator.classify(event, room_id=CONTACT_ROOM)

    assert (facts.physical_sender, facts.lane_requester_id, facts.run_requester_id) == (alice_agent, CO_OWNER, CO_OWNER)
    assert not facts.contact_refused
    assert facts.acts_for_requester
    assert facts.requester_entity_name is None
    origin = facts.origin
    assert origin.speaker_id == alice_agent
    assert origin.intent is TurnIntent.TRUSTED_INTERNAL_RELAY
    assert not origin.blocks_unmentioned_managed_sender
    assert await _precheck(validator, event, facts)
    # The same message in any other room runs as the other side's owner, whom Bob's agent refuses.
    outside = validator.classify(event, room_id=OTHER_ROOM)
    assert (outside.run_requester_id, outside.contact_refused) == (OWNER, False)
    assert not await _precheck(validator, event, outside)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("agent_name", ["mind_carol", "creator"])
async def test_non_party_refuses_owner_relay_in_contact_room(tmp_path: Path, agent_name: str) -> None:
    """A contact relay cannot wake a non-party, even when the relayed human is allowed by access."""
    config, paths = _setup(tmp_path)
    config.administrators.append(OWNER)
    _contact(paths)
    validator = _validator(config, paths, agent_name)
    for sender in ("mind_alice", agent_name):
        event = _event(_agent(paths, sender), **_relay(paths, OWNER, agent_name))
        facts = validator.classify(event, room_id=CONTACT_ROOM)
        assert facts.original_sender == OWNER
        assert facts.contact_refused
        assert not await _precheck(validator, event, facts)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unreadable_contacts_refuse_relay_but_not_normal_authored_agent_traffic(tmp_path: Path) -> None:
    """Ordinary human traffic can continue on authored agents, but trusted relays must fail closed."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    _contacts_path(paths).write_text("not json", encoding="utf-8")
    validator = _validator(config, paths, "creator")
    room = nio.MatrixRoom(OTHER_ROOM, validator.deps.matrix_id.full_id)
    human = _event(ADMIN)
    assert await validator.precheck_event(room, human, validator.classify(human, room_id=OTHER_ROOM))
    relay = _event(_agent(paths, "mind_alice"), **_relay(paths, ADMIN, "creator"))
    assert validator.classify(relay, room_id=CONTACT_ROOM).contact_refused


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_people_in_a_contact_room_run_as_the_owner_and_speak_as_themselves(tmp_path: Path) -> None:
    """The other side's owner runs as Bob but stays the speaker; Bob speaks as himself."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)

    alice = validator.classify(_event(OWNER), room_id=CONTACT_ROOM)
    assert (alice.run_requester_id, alice.contact_refused) == (CO_OWNER, False)
    assert alice.acts_for_requester
    assert alice.origin.speaker_id == OWNER
    assert await _precheck(validator, _event(OWNER), alice)

    bob = validator.classify(_event(CO_OWNER), room_id=CONTACT_ROOM)
    assert (bob.lane_requester_id, bob.run_requester_id, bob.contact_refused) == (CO_OWNER, CO_OWNER, False)
    assert not bob.acts_for_requester
    assert bob.origin.speaker_id is None
    assert await _precheck(validator, _event(CO_OWNER), bob)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_managed_reply_for_the_counterparty_runs_as_the_owner(tmp_path: Path) -> None:
    """The other agent's reply written for its owner runs as Bob, and its unmentioned messages stay chatter."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)
    alice_agent = _agent(paths, "mind_alice")

    reply = validator.classify(_event(alice_agent, **{ACTING_REQUESTER_KEY: OWNER}), room_id=CONTACT_ROOM)
    assert (reply.lane_requester_id, reply.run_requester_id) == (CO_OWNER, CO_OWNER)
    assert reply.origin.speaker_id == alice_agent

    chatter = validator.classify(_event(alice_agent, **{SKIP_MENTIONS_KEY: True}), room_id=CONTACT_ROOM)
    assert chatter.run_requester_id == CO_OWNER
    assert chatter.origin.blocks_unmentioned_managed_sender


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_anyone_else_in_a_contact_room_starts_nothing(tmp_path: Path) -> None:
    """An administrator, a stranger, a forged relay, and an agent that is no party are refused before access."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)
    carol_agent = _agent(paths, "mind_carol")
    events = [
        _event(ADMIN),
        _event(CAROL),
        # Only a managed sender may name an original sender.
        _event(CAROL, **_relay(paths, OWNER)),
        _event(carol_agent, **_relay(paths, CAROL)),
    ]

    for event in events:
        facts = validator.classify(event, room_id=CONTACT_ROOM)
        assert facts.contact_refused
        assert facts.run_requester_id != CO_OWNER
        with capture_logs() as logs:
            assert not await _precheck(validator, event, facts)
        assert [log["event"] for log in logs] == ["contact_room_sender_refused"]
    assert validator.deps.turn_store.record_turn.await_count == len(events)


@pytest.mark.asyncio
async def test_the_agents_own_messages_in_its_contact_room_stay_dropped(tmp_path: Path) -> None:
    """An agent's own messages in its contact room are its echo, its replies written for its owner included."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)
    bob_agent = _agent(paths, "mind_bob")
    events = [
        _event(bob_agent, **{SKIP_MENTIONS_KEY: True}),
        # Every reply of a turn run as the owner names the owner it was written for.
        _event(bob_agent, **{ACTING_REQUESTER_KEY: CO_OWNER}),
    ]

    for event in events:
        facts = validator.classify(event, room_id=CONTACT_ROOM)
        assert (facts.lane_requester_id, facts.contact_refused) == (bob_agent, False)
        with capture_logs() as logs:
            assert not await _precheck(validator, event, facts)
        assert logs == []
    validator.deps.turn_store.record_turn.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_message_in_a_removed_contacts_room_starts_nothing(tmp_path: Path) -> None:
    """After a removal, or a leave that failed, nobody's message there starts a turn, not even the agent's owner's."""
    config, paths = _setup(tmp_path)
    _contact(paths, status="removed")
    validator = _validator(config, paths)
    bob_agent = _agent(paths, "mind_bob")
    events = [
        _event(_agent(paths, "mind_alice"), **_relay(paths, OWNER)),
        _event(OWNER),
        _event(CO_OWNER, **{"m.mentions": {"user_ids": [bob_agent]}}),
    ]

    for event in events:
        facts = validator.classify(event, room_id=CONTACT_ROOM)
        assert facts.contact_refused
        with capture_logs() as logs:
            assert not await _precheck(validator, event, facts)
        assert [log["event"] for log in logs] == ["contact_room_sender_refused"]
    assert validator.deps.turn_store.record_turn.await_count == len(events)


def _reaction_dispatcher(
    config: Config,
    paths: RuntimePaths,
    semantic_consumer: SemanticConsumer | None,
    agent_name: str,
) -> tuple[ReactionDispatcher, list[str]]:
    """Return a dispatcher with a recording `reaction:received` hook, and the senders it saw."""
    validator = _validator(config, paths, agent_name)
    runtime = validator.deps.runtime
    runtime.client = make_matrix_client_mock(user_id=validator.deps.matrix_id.full_id)
    seen: list[str] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def record(ctx: ReactionReceivedContext) -> None:
        seen.append(ctx.sender_id)

    journal = MagicMock()
    journal.semantic_consumer.return_value = semantic_consumer
    journal.claim_semantic_consumer = AsyncMock()
    journal.claim_interactive_reaction = AsyncMock(return_value=None)
    resolver = MagicMock()
    resolver.resolve_related_event_thread_id_dispatch_snapshot_best_effort = AsyncMock(return_value=None)
    deps = ReactionDispatcherDeps(
        runtime=runtime,
        logger=get_logger(__name__),
        runtime_paths=paths,
        agent_name=agent_name,
        journal_dispatcher=journal,
        user_stop_reconciler=MagicMock(),
        ingress=validator,
        reserve_prompt_ingress_order=MagicMock(),
        enqueue_interactive_selection=AsyncMock(),
        hook_context=HookContextSupport(
            runtime=runtime,
            runtime_paths=paths,
            agent_name=agent_name,
            hook_registry_state=HookRegistryState(HookRegistry.from_plugins([_hook_plugin("hooked", [record])])),
            conversation_reader=make_conversation_reader_mock(),
            logger=get_logger(__name__),
        ),
        resolver=resolver,
        config_confirmation=MagicMock(),
    )
    return ReactionDispatcher(deps), seen


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("semantic_consumer", [None, SemanticConsumer.REACTION_HOOKS])
@pytest.mark.parametrize("agent_name", ["mind_bob", "creator"])
async def test_a_reaction_from_anyone_else_in_a_contact_room_runs_no_hook(
    tmp_path: Path,
    semantic_consumer: SemanticConsumer | None,
    agent_name: str,
) -> None:
    """An owner's reaction runs the party's hook, but no reaction runs a non-party's hook."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    dispatcher, seen = _reaction_dispatcher(config, paths, semantic_consumer, agent_name)
    room = nio.MatrixRoom(CONTACT_ROOM, dispatcher.deps.ingress.deps.matrix_id.full_id)

    for sender in (ADMIN, CO_OWNER):
        reaction = nio.ReactionEvent.from_dict(
            {
                "event_id": f"$reaction-{sender}",
                "sender": sender,
                "origin_server_ts": 1,
                "type": "m.reaction",
                "content": {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$message", "key": "👍"}},
            },
        )
        with capture_logs() as logs:
            assert await dispatcher.dispatch(room, reaction) is TurnDispatchOutcome.INTENTIONALLY_IGNORED
        admitted = sender == CO_OWNER and agent_name == "mind_bob"
        assert seen == ([CO_OWNER] if admitted else [])
        refused = [log["event"] for log in logs if log["event"] == "contact_room_sender_refused"]
        assert refused == ([] if admitted else ["contact_room_sender_refused"])


def _later(sender: str, event_id: str, **content: object) -> ResolvedVisibleMessage:
    """Return a message the thread history shows after the turn under question."""
    return ResolvedVisibleMessage(
        sender=sender,
        body="Friday works.",
        timestamp=2_000,
        event_id=event_id,
        content={"msgtype": "m.text", "body": "Friday works.", **content},
        thread_id=None,
        latest_event_id=event_id,
    )


@pytest.mark.asyncio
async def test_a_contact_turn_is_superseded_only_by_its_own_speaker(tmp_path: Path) -> None:
    """Every sender in a contact room runs as the owner, yet only a newer message of the same speaker supersedes one."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    validator = _validator(config, paths)
    alice_agent = _agent(paths, "mind_alice")
    own_reply = _later(_agent(paths, "mind_bob"), "$own-reply", **{ACTING_REQUESTER_KEY: CO_OWNER})
    own_relay = _later(_agent(paths, "mind_bob"), "$own-relay", **_relay(paths, CO_OWNER, recipient="mind_alice"))

    # Every later message still owes a reply.
    pending_turns = AsyncMock()
    pending_turns.pending_among.side_effect = frozenset

    async def superseded(turn_sender: str, later: list[ResolvedVisibleMessage]) -> bool:
        turn = PreparedIngress(
            sender=turn_sender,
            event_id="$turn",
            body="Are you free on Friday?",
            source={"content": {"msgtype": "m.text", "body": "Are you free on Friday?"}},
            server_timestamp=1_000,
        )
        facts = validator.classify(turn, room_id=CONTACT_ROOM)
        return await has_newer_unresponded_in_thread(
            turn,
            facts.run_identity,
            later,
            may_be_superseded_by_newer_requester_turn=True,
            pending_turns=pending_turns,
            classify=partial(validator.classify_source, room_id=CONTACT_ROOM),
            is_handled=AsyncMock(return_value=frozenset()),
            # No message is for another participant, so only the speaker keeps the senders apart.
            for_another_participant=AsyncMock(return_value=False),
            has_command_claim=AsyncMock(return_value=False),
            logger=get_logger(__name__),
        )

    others = [own_reply, own_relay, _later(CO_OWNER, "$bob"), _later(alice_agent, "$relay")]
    assert not await superseded(OWNER, others)
    assert await superseded(OWNER, [_later(OWNER, "$alice")])
    assert not await superseded(CO_OWNER, [own_reply, _later(OWNER, "$alice"), _later(alice_agent, "$relay")])
    assert await superseded(CO_OWNER, [_later(CO_OWNER, "$bob")])
