"""Focused tests for requester identity resolution at ingress."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.commands.parsing import CommandType
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.constants import (
    ACTING_REQUESTER_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    ROUTE_EVENT_TYPE,
    SOURCE_KIND_KEY,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_KEY,
    TOOL_TRACE_CONTENT_KEY,
    TURN_RESTRICTIONS_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
)
from mindroom.contacts.store import _contacts_path
from mindroom.dispatch_handoff import dispatch_prompt_for_event
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    HOOK_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    INTERACTIVE_SELECTION_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
)
from mindroom.entity_resolution import mindroom_user_id
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.journal_dispatch import _route_as_message
from mindroom.matrix.message_builder import build_matrix_edit_content
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    MALFORMED_TURN_RESTRICTIONS,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from mindroom.turns.facts import command_for, is_voice_echo
from tests.access_schema_support import with_current_room_member_access
from tests.conftest import bind_runtime_paths, parsed_route, runtime_paths_for, test_runtime_paths
from tests.identity_helpers import entity_ids
from tests.runtime_fakes import ready_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.matrix.identity import MatrixID


@pytest.mark.asyncio
async def test_trusted_relay_resolves_requester_and_allows_self_authored_ingress(tmp_path: Path) -> None:
    """Trusted relays should preserve human requesters without trusting outsiders."""
    canonical_human = "@human:localhost"
    bridge_human = "@bridge_human:localhost"
    config = bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={"test_agent": {"display_name": "Test Agent"}},
                bot_accounts=["@bridge_bot:localhost"],
                mindroom_user=MindRoomUserConfig(),
                models={"default": {"provider": "openai", "id": "test-model"}},
                authorization={"aliases": {canonical_human: [bridge_human]}},
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    internal_user_id = mindroom_user_id(config, runtime_paths)
    assert internal_user_id is not None
    non_human_senders = (
        ids["test_agent"].full_id,
        ids["router"].full_id,
        "@bridge_bot:localhost",
        internal_user_id,
    )
    config.authorization.aliases[canonical_human].extend(non_human_senders)
    config.defaults.enable_streaming = False
    runtime = BotRuntimeState(orchestrator=ready_runtime(config, runtime_paths))
    turn_store = MagicMock()
    turn_store.is_handled = AsyncMock(return_value=False)
    turn_policy = MagicMock()
    turn_policy.can_reply_to_sender_in_room.return_value = True
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=runtime_paths,
            agent_name="test_agent",
            matrix_id=ids["test_agent"],
            turn_store=turn_store,
            turn_policy=turn_policy,
            settle_ignored_sources=AsyncMock(),
        ),
    )
    content = {
        "msgtype": "m.text",
        "body": "relay",
        ORIGINAL_SENDER_KEY: bridge_human,
        SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    }

    router_relay = validator.classify_source(ids["router"].full_id, {"content": content}, room_id="!room:localhost")
    assert router_relay.lane_requester_id == canonical_human
    # A router relay of a human's message reads only the context the relay names.
    assert router_relay.router_relay
    assert router_relay.original_sender_is_human
    assert router_relay.trusted_user_relay
    assert validator.classify_source(
        "@untrusted:localhost",
        {"content": content},
        room_id="!room:localhost",
    ).lane_requester_id == ("@untrusted:localhost")
    agent_id = ids["test_agent"]
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$spawn",
            "sender": agent_id.full_id,
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": f"{agent_id.full_id} do work",
                "m.mentions": {"user_ids": [agent_id.full_id]},
                ORIGINAL_SENDER_KEY: bridge_human,
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            },
        },
    )
    room = nio.MatrixRoom("!room:localhost", agent_id.full_id)

    facts = validator.classify(event, room_id=room.room_id)
    assert facts.lane_requester_id == canonical_human
    assert await validator.precheck_event(room, event, facts)
    # The router's visible transcript of human or bot-account audio is display-only history.
    for audio_sender in (bridge_human, "@bridge_bot:localhost"):
        echo_content = {
            ORIGINAL_SENDER_KEY: audio_sender,
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
        }
        assert is_voice_echo(
            validator.classify_source(ids["router"].full_id, {"content": echo_content}, room_id=room.room_id),
            echo_content,
        )

    for non_human_sender in non_human_senders:
        assert (
            validator.classify_source(non_human_sender, None, room_id=room.room_id).lane_requester_id
            == non_human_sender
        )

    self_echo = nio.RoomMessageText.from_dict(
        {
            "event_id": "$self-echo",
            "sender": agent_id.full_id,
            "origin_server_ts": 1234567890,
            "content": {"msgtype": "m.text", "body": "self echo"},
        },
    )
    assert not await validator.precheck_event(room, self_echo, validator.classify(self_echo, room_id=room.room_id))

    # A relayed or scheduled bot account stays the requester its access applies to; the internal account never does.
    for non_human_sender, expected_requester in (
        ("@bridge_bot:localhost", "@bridge_bot:localhost"),
        (internal_user_id, agent_id.full_id),
    ):
        for source_kind in (TRUSTED_INTERNAL_RELAY_SOURCE_KIND, SCHEDULED_SOURCE_KIND):
            assert (
                validator.classify_source(
                    agent_id.full_id,
                    {"content": {ORIGINAL_SENDER_KEY: non_human_sender, SOURCE_KIND_KEY: source_kind}},
                    room_id=room.room_id,
                ).lane_requester_id
                == expected_requester
            )
        # The router relays a bot account as itself, never as a human's handoff.
        router_relay = validator.classify_source(
            ids["router"].full_id,
            {"content": {ORIGINAL_SENDER_KEY: non_human_sender, SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND}},
            room_id=room.room_id,
        )
        assert router_relay.router_relay is (non_human_sender == "@bridge_bot:localhost")
        assert not router_relay.original_sender_is_human
        assert not router_relay.trusted_user_relay


def _validator(tmp_path: Path) -> tuple[IngressValidator, dict[str, MatrixID]]:
    """Return a validator over a registry with a router and two agents."""
    config = bind_runtime_paths(
        Config(
            agents={"general": {"display_name": "General"}, "research": {"display_name": "Research"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    runtime = BotRuntimeState(orchestrator=ready_runtime(config, runtime_paths))
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=runtime_paths,
            agent_name="general",
            matrix_id=ids["general"],
            turn_store=MagicMock(),
            turn_policy=MagicMock(),
            settle_ignored_sources=AsyncMock(),
        ),
    )
    return validator, ids


def test_only_trusted_ingress_reads_policy_and_binds_a_per_fire_scope_once(tmp_path: Path) -> None:
    """A managed trigger can bind its scope at the native root; raw user content cannot."""
    validator, ids = _validator(tmp_path)
    room_id = "!room:localhost"
    sender = ids["research"].full_id
    scope = GitHubPRScope("github", "@user:localhost", "general", room_id, None, "1" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    content = {
        SOURCE_KIND_KEY: REACTIVE_TRIGGER_SOURCE_KIND,
        PER_FIRE_THREAD_ROOT_KEY: True,
        TURN_RESTRICTIONS_KEY: restrictions.to_dict(),
    }
    source = {"event_id": "$created", "content": content}
    assert not validator.classify_source("@user:localhost", source, room_id=room_id).origin.restrictions.is_restricted
    facts = validator.classify_source(sender, source, room_id=room_id)
    bound = TurnRestrictions(
        restrictions.denied | {SCRIPT_CHECK_WRITE_CAPABILITY},
        replace(scope, thread_id="$created"),
    )
    assert facts.restrictions == facts.origin.restrictions == bound

    content[TURN_RESTRICTIONS_KEY] = bound.to_dict()
    assert validator.classify_source(sender, {**source, "event_id": "$other"}, room_id=room_id).restrictions == bound

    content[TURN_RESTRICTIONS_KEY] = {"denied": "malformed"}
    # The same untrusted field is ignored, whereas a trusted corrupt value fails closed.
    assert not validator.classify_source("@user:localhost", source, room_id=room_id).restrictions.is_restricted
    assert validator.classify_source(sender, source, room_id=room_id).restrictions == TurnRestrictions(
        MALFORMED_TURN_RESTRICTIONS.denied | {SCRIPT_CHECK_WRITE_CAPABILITY},
    )


@pytest.mark.parametrize("source_kind", [MESSAGE_SOURCE_KIND, REACTIVE_TRIGGER_SOURCE_KIND])
def test_retired_bot_ingress_keeps_denials_but_not_requester_authority(tmp_path: Path, source_kind: str) -> None:
    """A sender that leaves config can attest to its denials but not act for anyone or carry a PR exception."""
    validator, ids = _validator(tmp_path)
    room_id = "!room:localhost"
    sender, requester = ids["research"].full_id, "@user:localhost"
    scope = GitHubPRScope("github", requester, "general", room_id, "$thread", "1" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    content = {
        ORIGINAL_SENDER_KEY: requester,
        ACTING_REQUESTER_KEY: requester,
        SOURCE_KIND_KEY: source_kind,
        HOOK_SOURCE_KEY: "github_pr:github",
        TURN_RESTRICTIONS_KEY: restrictions.to_dict(),
    }
    event = _text(sender, "restricted", **content)
    current = validator.classify(event, room_id=room_id)
    assert current.run_requester_id == requester
    if source_kind == REACTIVE_TRIGGER_SOURCE_KIND:
        assert current.automation_origin == source_kind
        assert current.restrictions == replace(
            restrictions,
            denied=restrictions.denied | {SCRIPT_CHECK_WRITE_CAPABILITY},
        )
    else:
        assert current.restrictions == restrictions

    del validator.deps.runtime.config.agents["research"]
    retired = validator.classify(event, room_id=room_id)
    assert retired.restrictions == retired.origin.restrictions == restrictions.derived()
    assert not retired.sender_is_managed
    assert retired.source_kind == MESSAGE_SOURCE_KIND
    assert retired.lane_requester_id == retired.run_requester_id == sender
    assert retired.original_sender is retired.acting_requester_id is None
    assert retired.hook_source is retired.automation_origin is None


def test_retired_bot_edit_keeps_denials_but_is_not_a_managed_final_reply(tmp_path: Path) -> None:
    """A native completed edit carries policy on both ingress paths but only a current bot can finalize a reply."""
    validator, ids = _validator(tmp_path)
    room_id = "!room:localhost"
    restrictions = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    edit = nio.RoomMessageText.from_dict(
        {
            "event_id": "$finished",
            "sender": ids["research"].full_id,
            "origin_server_ts": 1,
            "content": build_matrix_edit_content(
                "$placeholder",
                {
                    "msgtype": "m.text",
                    "body": "Finished",
                    STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
                    TURN_RESTRICTIONS_KEY: restrictions.to_dict(),
                },
            ),
        },
    )
    reply = validator.entity_final_reply(edit)
    assert reply is not None
    current = validator.classify(reply, room_id=room_id)
    assert current.discovery_event_id == "$placeholder"
    assert current.restrictions == restrictions

    del validator.deps.runtime.config.agents["research"]
    assert validator.entity_final_reply(edit) is None
    retired = validator.classify(edit, source_kind=EDIT_SOURCE_KIND, room_id=room_id)
    assert retired.discovery_event_id is None
    assert retired.source_kind == EDIT_SOURCE_KIND
    assert retired.restrictions == restrictions


@pytest.mark.asyncio
@pytest.mark.parametrize("may_reply", [True, False])
async def test_a_reply_decision_settles_what_it_refuses_before_the_fence_opens(tmp_path: Path, may_reply: bool) -> None:
    """A decision whose requester lost reply access settles its sources while a configuration change still waits."""
    validator, _ids = _validator(tmp_path)
    gate = validator.deps.runtime.response_admission_gate
    validator.deps.turn_policy.can_reply_to_sender_in_room.return_value = may_reply
    held_while_settling: list[int] = []

    async def settle(event_ids: tuple[str, ...]) -> None:
        held_while_settling.append(gate.in_flight_response_count)
        assert event_ids == ("$source",)

    validator = IngressValidator(replace(validator.deps, settle_ignored_sources=settle))

    async with validator.admitted_reply_decision(
        "@user:localhost",
        "!room:localhost",
        unanswered=("$source",),
    ) as allowed:
        assert gate.in_flight_response_count == 1
        assert gate.close_if_idle() is False

    assert allowed is may_reply
    assert held_while_settling == ([] if may_reply else [1])
    assert gate.in_flight_response_count == 0
    validator.deps.turn_policy.can_reply_to_sender_in_room.assert_called_once_with("@user:localhost", "!room:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize("routes", [True, False])
async def test_a_steward_takes_a_message_it_only_routes_past_the_reply_gates(tmp_path: Path, routes: bool) -> None:
    """Permission to route admits a message to the turn that plans it, and to no decision that only answers."""
    validator, _ids = _validator(tmp_path)
    policy = validator.deps.turn_policy
    policy.can_reply_to_sender_in_room.return_value = False
    policy.routes_for_sender_in_room.return_value = routes
    validator.deps.turn_store.is_handled = AsyncMock(return_value=False)
    validator.deps.turn_store.record_turn = AsyncMock()
    room = nio.MatrixRoom("!room:localhost", validator.deps.matrix_id.full_id)
    event = _text("@user:localhost", "hello")

    prechecked = await validator.precheck_event(room, event, validator.classify(event, room_id=room.room_id))
    async with validator.admitted_reply_decision("@user:localhost", room.room_id, unanswered=("$text",)) as answers:
        pass
    async with validator.admitted_reply_decision(
        "@user:localhost",
        room.room_id,
        unanswered=("$text",),
        or_routed=True,
    ) as plans:
        pass

    assert (prechecked, answers, plans) == (routes, False, routes)


def _text(sender: str, body: str, **content: object) -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "event_id": "$text",
            "sender": sender,
            "origin_server_ts": 1,
            "content": {"msgtype": "m.text", "body": body, **content},
        },
    )


def test_only_a_managed_sender_supplies_hook_metadata(tmp_path: Path) -> None:
    """A person's message carrying hook metadata is an ordinary turn; the same content from an entity is a hook's."""
    validator, ids = _validator(tmp_path)
    hook_content = {HOOK_SOURCE_KEY: "automation/dreaming", HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2}

    person = validator.classify(_text("@user:localhost", "hello", **hook_content), room_id="!room:localhost")
    entity = validator.classify(_text(ids["research"].full_id, "hello", **hook_content), room_id="!room:localhost")

    assert (person.hook_source, person.message_received_depth) == (None, 0)
    assert (entity.hook_source, entity.message_received_depth) == ("automation/dreaming", 2)


def test_classification_keeps_the_four_identities_apart(tmp_path: Path) -> None:
    """The physical sender, lane requester, run requester, and relay bits each answer their own question."""
    validator, ids = _validator(tmp_path)
    research = ids["research"].full_id
    router = ids["router"].full_id

    agent_reply = validator.classify(
        _text(research, "@general over to you", **{ACTING_REQUESTER_KEY: "@user:localhost"}),
        room_id="!room:localhost",
    )
    assert (agent_reply.physical_sender, agent_reply.lane_requester_id, agent_reply.run_requester_id) == (
        research,
        research,
        "@user:localhost",
    )
    assert agent_reply.acts_for_requester
    assert agent_reply.origin.acting_sender_id == research
    assert agent_reply.origin.speaker_id == research
    assert not agent_reply.contact_refused

    human_relay = validator.classify(
        _text(
            router,
            "@general help",
            **{ORIGINAL_SENDER_KEY: "@user:localhost", SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND},
        ),
        room_id="!room:localhost",
    )
    assert (human_relay.physical_sender, human_relay.run_requester_id) == (router, "@user:localhost")
    assert human_relay.router_relay
    assert human_relay.trusted_user_relay
    assert human_relay.origin.intent is TurnIntent.ROUTER_HANDOFF
    # The relayed human speaks the message the router relayed.
    assert human_relay.origin.speaker_id is None


def test_an_agent_that_cannot_be_a_contact_party_never_reads_the_contacts_store(tmp_path: Path) -> None:
    """Only a personal agent with contacts reads the store, so an unreadable store leaves every other agent's ingress."""
    validator, _ids = _validator(tmp_path)
    store = _contacts_path(validator.deps.runtime_paths)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("not json", encoding="utf-8")

    facts = validator.classify(_text("@user:localhost", "hello"), room_id="!room:localhost")

    assert (facts.run_requester_id, facts.contact_refused) == ("@user:localhost", False)


def test_a_room_level_router_handoff_names_the_human_message_it_relays(tmp_path: Path) -> None:
    """A room-mode handoff, which clients do not show as a reply, still aliases the human message it relays."""
    validator, ids = _validator(tmp_path)
    relay = _text(
        ids["router"].full_id,
        "@general could you help with this?",
        **{
            ORIGINAL_SENDER_KEY: "@user:localhost",
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            "m.relates_to": {"io.mindroom.in_reply_to": {"event_id": "$human"}},
        },
    )

    assert validator.classify(relay, room_id="!room:localhost").discovery_event_id == "$human"


@pytest.mark.parametrize("steward", ["router", "research"])
def test_a_route_is_trusted_from_any_managed_account_and_names_the_message_it_routes(
    tmp_path: Path,
    steward: str,
) -> None:
    """The room's steward is the owner account or an agent, and its route runs for the person it names."""
    validator, ids = _validator(tmp_path)
    route = _route(ids[steward].full_id, ids["general"].full_id)

    facts = validator.classify(_route_as_message(route), room_id="!room:localhost")

    assert (facts.routed_event_id, facts.discovery_event_id) == ("$human", "$human")
    assert facts.discovery_event_ids == ("$earlier", "$human")
    assert facts.run_requester_id == "@user:localhost"
    assert facts.router_relay
    assert facts.origin.intent is TurnIntent.ROUTER_HANDOFF


def _route(sender: str, entity: str) -> nio.UnknownEvent:
    """Return the hidden route event one account sent to route `$human` to an entity."""
    return parsed_route(
        {
            ROUTE_EVENT_TYPE: {"entity": entity, "event_ids": ["$earlier", "$human"]},
            ORIGINAL_SENDER_KEY: "@user:localhost",
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        },
        sender=sender,
        origin_server_ts=1,
    )


def test_route_content_from_an_unmanaged_account_is_not_a_route(tmp_path: Path) -> None:
    """Only an account the identity registry manages may route."""
    validator, ids = _validator(tmp_path)
    forged = _route_as_message(_route("@user:localhost", ids["general"].full_id))

    facts = validator.classify(forged, room_id="!room:localhost")

    assert (facts.routed_event_id, facts.discovery_event_id, facts.router_relay) == (None, None, False)
    assert facts.run_requester_id == "@user:localhost"
    assert facts.origin.intent is TurnIntent.USER_MESSAGE


def test_a_message_that_carries_route_content_is_not_a_route(tmp_path: Path) -> None:
    """Only a route event is a route: the same content in a managed account's ordinary message routes nothing."""
    validator, ids = _validator(tmp_path)
    content = _route(ids["research"].full_id, ids["general"].full_id).source["content"]

    facts = validator.classify(_text(ids["research"].full_id, "hello", **content), room_id="!room:localhost")

    assert (facts.routed_event_id, facts.discovery_event_id, facts._routed, facts.router_relay) == (
        None,
        None,
        False,
        False,
    )


def _entity_final_reply_with_tool_markers(validator: IngressValidator, sender: str) -> nio.RoomMessageFormatted:
    """Return an entity's completed reply, delivered as an edit of its placeholder, whose text follows tool markers."""
    body = "🔧 `search` [1]\n\n!help"
    edit = nio.RoomMessageText.from_dict(
        {
            "event_id": "$final",
            "sender": sender,
            "origin_server_ts": 1,
            "content": {
                "msgtype": "m.text",
                "body": f"* {body}",
                "m.new_content": {
                    "msgtype": "m.text",
                    "body": body,
                    STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
                    TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": []},
                },
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$placeholder"},
                STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
            },
        },
    )
    final_reply = validator.entity_final_reply(edit)
    assert final_reply is not None
    return final_reply


def _sidecar_text(sender: str) -> nio.RoomMessageFile:
    event = nio.Event.parse_event(
        {
            "event_id": "$sidecar",
            "sender": sender,
            "origin_server_ts": 1,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.file",
                "body": "!help [Message continues in attached file]",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                "url": "mxc://server/sidecar",
            },
        },
    )
    assert isinstance(event, nio.RoomMessageFile)
    return event


_COMMAND = "command"
_CONVERSATION = "conversation"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("plain message", _COMMAND),
        ("agent-written message", _COMMAND),
        ("sidecar text", _COMMAND),
        ("finished reply with tool markers", _COMMAND),
        # A plugin or an agent can write this text, yet it would run with a person's authority.
        ("hook", _CONVERSATION),
        ("hook_dispatch", _CONVERSATION),
        ("external_trigger", _CONVERSATION),
        ("reactive_trigger", _CONVERSATION),
        ("trusted_internal_relay", _CONVERSATION),
        ("scheduled", _CONVERSATION),
        ("silent_scheduled", _CONVERSATION),
        ("untrusted scheduled claim", _COMMAND),
        ("voice transcript", _CONVERSATION),
        ("voice raw-audio fallback", _CONVERSATION),
        ("image caption", _CONVERSATION),
        ("file caption", _CONVERSATION),
        ("interactive selection", _CONVERSATION),
        ("edit regeneration", _CONVERSATION),
        ("batch of two messages", _CONVERSATION),
    ],
)
def test_command_rule_per_source_kind(tmp_path: Path, case: str, expected: str) -> None:
    """One rule decides, per source kind, whether a turn's canonical text is a command."""
    validator, ids = _validator(tmp_path)
    research = ids["research"].full_id
    human = "@user:localhost"
    source_count = 1
    command_text = "!help"
    automation_kinds = {
        "hook": HOOK_SOURCE_KIND,
        "hook_dispatch": HOOK_DISPATCH_SOURCE_KIND,
        "external_trigger": EXTERNAL_TRIGGER_SOURCE_KIND,
        "reactive_trigger": REACTIVE_TRIGGER_SOURCE_KIND,
        "trusted_internal_relay": TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        "scheduled": SCHEDULED_SOURCE_KIND,
        "silent_scheduled": SILENT_SCHEDULE_SOURCE_KIND,
    }
    explicit_kinds = {
        "voice transcript": (VOICE_SOURCE_KIND, "🎤 !help"),
        "voice raw-audio fallback": (VOICE_SOURCE_KIND, "🎤 !help"),
        "image caption": (IMAGE_SOURCE_KIND, "!help"),
        "file caption": (MEDIA_SOURCE_KIND, "!help"),
        "interactive selection": (INTERACTIVE_SELECTION_SOURCE_KIND, "!help"),
        "edit regeneration": (EDIT_SOURCE_KIND, "!help"),
    }
    if case in automation_kinds:
        content: dict[str, object] = {SOURCE_KIND_KEY: automation_kinds[case], ORIGINAL_SENDER_KEY: human}
        facts = validator.classify(_text(ids["router"].full_id, command_text, **content), room_id="!room:localhost")
    elif case in explicit_kinds:
        source_kind, command_text = explicit_kinds[case]
        facts = validator.classify(_text(human, command_text), source_kind=source_kind, room_id="!room:localhost")
    elif case == "agent-written message":
        facts = validator.classify(
            _text(research, command_text, **{ACTING_REQUESTER_KEY: human}),
            room_id="!room:localhost",
        )
    elif case == "sidecar text":
        # A long text sent as a file is text; its full text arrives with normalization.
        facts = validator.classify(_sidecar_text(human), room_id="!room:localhost")
    elif case == "finished reply with tool markers":
        final_reply = _entity_final_reply_with_tool_markers(validator, research)
        facts = validator.classify(final_reply, room_id="!room:localhost")
        assert final_reply.body.startswith("🔧")
        command_text = dispatch_prompt_for_event(final_reply)
    elif case == "untrusted scheduled claim":
        facts = validator.classify(
            _text(human, command_text, **{SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND}),
            room_id="!room:localhost",
        )
    else:
        facts = validator.classify(_text(human, command_text), room_id="!room:localhost")
        source_count = 2 if case == "batch of two messages" else 1

    unattended = case in automation_kinds and case != "trusted_internal_relay"
    assert facts.restrictions.denied == (frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}) if unattended else frozenset())

    command = command_for(facts, command_text, source_count)

    assert (_COMMAND if command is not None else _CONVERSATION) == expected
    if command is not None:
        assert command.type is CommandType.HELP


def test_transport_kind_outranks_content_and_the_router_acts_for_no_one(tmp_path: Path) -> None:
    """Media, voice, and edits keep the kind their transport fixes, and only a non-router entity acts for a requester."""
    validator, ids = _validator(tmp_path)
    content = {SOURCE_KIND_KEY: HOOK_SOURCE_KIND, ACTING_REQUESTER_KEY: "@user:localhost"}

    image = validator.classify(
        _text(ids["research"].full_id, "chart", **content),
        source_kind=IMAGE_SOURCE_KIND,
        room_id="!room:localhost",
    )
    router = validator.classify(
        _text(ids["router"].full_id, "@general over to you", **{ACTING_REQUESTER_KEY: "@user:localhost"}),
        room_id="!room:localhost",
    )

    assert image.source_kind == IMAGE_SOURCE_KIND
    assert router.acting_requester_id is None
    assert router.run_requester_id == ids["router"].full_id
