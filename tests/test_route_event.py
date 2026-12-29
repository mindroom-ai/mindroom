"""Route wire compatibility and the real steward writer / journal decoder seam."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio  # type: ignore[import-untyped]
import pytest

from mindroom import constants
from mindroom import matrix_content_keys as content_keys
from mindroom.coalescing.batch import PendingEvent, build_prepared_turn, requester_coalescing_key
from mindroom.config.triggers import GitHubEventSourceConfig
from mindroom.conversation_resolver import MessageContext
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import (
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
)
from mindroom.journal_dispatch import _route_as_message
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.media import is_matrix_media_dispatch_event
from mindroom.matrix.message_content import MXC_TEXT_MAX_BYTES
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.message_target import MessageTarget
from mindroom.mid_turn import MidTurnMode
from mindroom.router.relay import execute_router_relay
from mindroom.router.route_event import ParsedRoute, build_route_content, parse_route_payload
from mindroom.routing_judgment import ResponderSelection
from mindroom.tool_system.tool_function import check_turn_restrictions
from mindroom.turn_policy import PreparedDispatch
from mindroom.turn_record import PreparedVoiceSource, SourceDisposition
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
    github_allowed_repos_digest,
)
from mindroom.turns.dispatch import _PreparedTextDispatch
from tests.agent_tool_helpers import toolkit_offers
from tests.support.delivery import parsed_route
from tests.test_routing_regression import _router_readiness_event, _selective_router_recovery_runtime
from tests.test_turns_focused import _thread_upload_event

if TYPE_CHECKING:
    from pathlib import Path


_ENTITY = "@first:example.org"
_OTHER = "@second:example.org"


def test_route_wire_round_trip_matches_the_existing_json() -> None:
    """Keep field presence and order, UTF-8 text, and JSON lists byte-for-byte."""
    content = build_route_content(
        provenance=UNRESTRICTED_OUTPUT,
        entity=_ENTITY,
        event_ids=["$voice", "$text"],
        thread_id="$root",
        has_media=False,
        team_members=[_ENTITY, _OTHER],
        body="Réponds à ceci",
        prompt_is_structured=True,
        extra_content={constants.MID_TURN_MODE_KEY: "steer"},
        source_content={
            content_keys.ROUTE_REVISION_KEY: [42, "$edit"],
            content_keys.ROUTE_DISPOSITION_KEY: SourceDisposition.GOAL_USAGE.value,
        },
        voice_transcripts={"$voice": "Bonjour"},
        max_bytes=MXC_TEXT_MAX_BYTES,
    )
    encoded = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    assert encoded == (
        '{"io.mindroom.mid_turn":"steer","io.mindroom.route":{"entity":"@first:example.org",'
        '"event_ids":["$voice","$text"],"has_media":false,"thread_id":"$root",'
        '"entities":["@first:example.org","@second:example.org"]},"io.mindroom.voice_transcripts":{"$voice":"Bonjour"},'
        '"body":"Réponds à ceci","io.mindroom.route_prompt_structured":true,"io.mindroom.route_revision":[42,"$edit"]}'
    )
    decoded = json.loads(encoded)
    parsed = parse_route_payload(decoded)
    assert parsed == ParsedRoute(
        ["$voice", "$text"],
        [_ENTITY, _OTHER],
        "$root",
        {
            content_keys.ROUTE_EVENT_TYPE: ["$voice", "$text"],
            content_keys.ROUTE_HAS_MEDIA_KEY: False,
            content_keys.ROUTE_TEAM_OWNER_KEY: _ENTITY,
        },
        "Réponds à ceci",
        decoded,
    )
    message = _route_as_message(parsed_route(decoded, sender=_OTHER))
    assert message.source[content_keys.ROUTE_EVENT_TYPE] == ["$voice", "$text"]
    assert message.source[content_keys.ROUTE_TEAM_OWNER_KEY] == _ENTITY
    assert message.source[content_keys.ROUTE_HAS_MEDIA_KEY] is False
    assert message.source["content"][content_keys.ROUTE_REVISION_KEY] == [42, "$edit"]


@pytest.mark.parametrize(
    ("content", "error", "match"),
    [
        (None, ValueError, "wrong event type or names nothing"),
        ({content_keys.ROUTE_EVENT_TYPE: []}, ValueError, "wrong event type or names nothing"),
        (
            {content_keys.ROUTE_EVENT_TYPE: {"entity": _ENTITY, "event_ids": []}},
            TypeError,
            "does not name its responder",
        ),
        (
            {content_keys.ROUTE_EVENT_TYPE: {"entity": _ENTITY, "event_ids": ["$text"], "thread_id": 3}},
            TypeError,
            "does not name its responder",
        ),
        (
            {
                content_keys.ROUTE_EVENT_TYPE: {
                    "entity": _ENTITY,
                    "event_ids": ["$text"],
                    "entities": [_ENTITY, _ENTITY],
                },
            },
            TypeError,
            "team members must be distinct Matrix user IDs",
        ),
        (
            {
                content_keys.ROUTE_EVENT_TYPE: {"entity": _ENTITY, "event_ids": ["$text"]},
                content_keys.ROUTE_VOICE_TRANSCRIPTS_KEY: {"$text": 3},
            },
            TypeError,
            "voice transcripts must map event IDs to strings",
        ),
    ],
)
def test_malformed_route_payload_keeps_its_validation_error(
    content: object,
    error: type[Exception],
    match: str,
) -> None:
    """Journal dispatch recognizes the same malformed inputs after extracting the decoder."""
    with pytest.raises(error, match=match):
        parse_route_payload(content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "schedule",
        "voice",
        "raw-voice",
        "attachment",
        "edited-steer",
        "team",
        "too-large",
        "watch",
        "untrusted",
        "non-watch",
    ],
)
async def test_steward_writer_context_survives_journal_normalization(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Compare the actual Matrix write to the normalized message, without using the allowlist as the oracle."""
    steward, healthy, peer, room = _selective_router_recovery_runtime(tmp_path)
    client = steward.client
    assert isinstance(client, AsyncMock)
    client.room_send.return_value = nio.RoomSendResponse.from_dict({"event_id": "$route"}, room_id=room.room_id)
    peer._first_sync_done = True
    selection = (
        ResponderSelection(team_members=("healthy", "stuck")) if case == "team" else ResponderSelection("healthy")
    )
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", AsyncMock(return_value=selection))
    event = _router_readiness_event("$source")
    extra: dict[str, object] = {}
    expected: dict[str, object] = {constants.MID_TURN_MODE_KEY: "auto"}
    media = []
    mode = MidTurnMode.AUTO
    body = event.body
    if case == "schedule":
        event.sender = healthy.matrix_id.full_id
        event.source["sender"] = event.sender
        event.source["content"] |= {
            constants.SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
            constants.PER_FIRE_THREAD_ROOT_KEY: True,
            content_keys.SCHEDULED_TASK_ID_KEY: "task-a",
        }
        extra |= {content_keys.SCHEDULED_MODEL_KEY: "other", content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 3}
        expected |= extra | {
            constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            constants.AUTOMATION_ORIGIN_KEY: SCHEDULED_SOURCE_KIND,
            content_keys.SCHEDULED_TASK_ID_KEY: "task-a",
            constants.TURN_RESTRICTIONS_KEY: {"denied": [SCRIPT_CHECK_WRITE_CAPABILITY]},
            constants.PER_FIRE_THREAD_ROOT_KEY: True,
            constants.PER_FIRE_THREAD_ROOT_EVENT_ID_KEY: event.event_id,
        }
    elif case in {"watch", "untrusted", "non-watch"}:
        event.sender = event.source["sender"] = event.sender if case == "untrusted" else healthy.matrix_id.full_id
        hook = "my_hook" if case == "non-watch" else "event_source:github:gh"
        event.source["content"][constants.HOOK_SOURCE_KEY] = hook
        extra[constants.HOOK_SOURCE_KEY] = "github_pr:spoofed"
        event.source["content"][content_keys.SCHEDULED_TASK_ID_KEY] = "not-a-schedule"
        extra[content_keys.SCHEDULED_TASK_ID_KEY] = "spoofed"
        if case == "watch":
            expected[constants.TURN_RESTRICTIONS_KEY] = {"denied": [AUTOMATION_WRITE_CAPABILITY]}
        elif case == "untrusted":
            event.source["content"][constants.TURN_RESTRICTIONS_KEY] = {"denied": [SLACK_WRITE_CAPABILITY]}
        extra[constants.TURN_RESTRICTIONS_KEY] = {"denied": [SLACK_WRITE_CAPABILITY]}
    elif case in {"voice", "raw-voice"}:
        flag = constants.VOICE_TRANSCRIPT_KEY if case == "voice" else constants.VOICE_RAW_AUDIO_FALLBACK_KEY
        extra[flag] = expected[flag] = True
        await steward._turn_store.record_prepared_voice(
            room.room_id,
            event.event_id,
            PreparedVoiceSource.from_content(body, extra, thread_id="$root"),
        )
        if case == "voice":
            expected[content_keys.ROUTE_VOICE_TRANSCRIPTS_KEY] = {event.event_id: body}
    elif case == "attachment":
        attachment = _thread_upload_event("m.file", event_id="$file", origin_server_ts=1_000)
        assert is_matrix_media_dispatch_event(attachment)
        media.append(attachment)
        client.download.return_value = MagicMock(spec=nio.DownloadResponse, body=b"notes")
    elif case == "edited-steer":
        event.source["content"][content_keys.ROUTE_REVISION_KEY] = [1_001, "$edit"]
        expected[content_keys.ROUTE_REVISION_KEY] = [1_001, "$edit"]
        mode = MidTurnMode.STEER
        expected[constants.MID_TURN_MODE_KEY] = mode.value
    elif case == "too-large":
        body = "x" * (MXC_TEXT_MAX_BYTES + 1)
        expected[content_keys.ROUTE_TOO_LARGE_KEY] = True

    await execute_router_relay(
        steward._turn_dispatcher.deps,
        room,
        event,
        (),
        None if case == "schedule" else "$root",
        body,
        requester_user_id="@user:localhost",
        restrictions=steward.ingress_validator.classify(event, room_id=room.room_id).restrictions,
        extra_content=extra,
        media_events=media,
        prompt_is_structured=case == "edited-steer",
        mid_turn_mode=mode,
    )

    client.room_send.assert_awaited_once()
    sent = client.room_send.await_args.kwargs
    assert sent["message_type"] == content_keys.ROUTE_EVENT_TYPE
    wire = sent["content"]
    message = _route_as_message(parsed_route(wire, sender=client.user_id))
    assert message.body == (content_keys.ROUTE_TOO_LARGE_NOTICE if case == "too-large" else body)
    normalized = message.source["content"]
    assert {key: normalized.get(key) for key in expected} == expected
    assert constants.HOOK_SOURCE_KEY not in wire
    assert (content_keys.SCHEDULED_TASK_ID_KEY in wire) is (case == "schedule")
    assert constants.HOOK_SOURCE_KEY not in normalized
    assert (constants.TURN_RESTRICTIONS_KEY in wire) is (case in {"watch", "schedule"})
    assert normalized[content_keys.ROUTE_PROMPT_STRUCTURED_KEY] is (case == "edited-steer")
    assert normalized[constants.ORIGINAL_SENDER_KEY] == "@user:localhost"
    assert message.source[content_keys.ROUTE_HAS_MEDIA_KEY] is (case == "attachment")
    if case == "attachment":
        assert len(normalized[constants.ATTACHMENT_IDS_KEY]) == 1
    if case == "team":
        assert set(normalized["m.mentions"]["user_ids"]) == {healthy.matrix_id.full_id, peer.matrix_id.full_id}
        assert message.source[content_keys.ROUTE_TEAM_OWNER_KEY] == wire[content_keys.ROUTE_EVENT_TYPE]["entity"]
    else:
        assert content_keys.ROUTE_TEAM_OWNER_KEY not in message.source
    assert {key: normalized[key] for key in wire if key not in {"body", content_keys.ROUTE_EVENT_TYPE}} == {
        key: value for key, value in wire.items() if key not in {"body", content_keys.ROUTE_EVENT_TYPE}
    }


def test_legacy_hidden_watch_route_converts_to_denials_without_a_scope() -> None:
    """A route already in a journal can still carry only the old watch hook field."""
    content = {
        content_keys.ROUTE_EVENT_TYPE: {"entity": _ENTITY, "event_ids": ["$text"]},
        constants.HOOK_SOURCE_KEY: "event_source:github:gh",
    }
    normalized = _route_as_message(parsed_route(content, sender=_OTHER)).source["content"]
    assert normalized[constants.TURN_RESTRICTIONS_KEY] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
    assert constants.HOOK_SOURCE_KEY not in normalized


@pytest.mark.asyncio
@pytest.mark.parametrize("conflicting_scope", [False, True])
async def test_steward_relays_the_batch_policy_not_the_primary_events_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    conflicting_scope: bool,
) -> None:
    """An unrestricted primary cannot erase an earlier denial, and conflicting scopes cannot grant an exception."""
    steward, responder, peer, room = _selective_router_recovery_runtime(tmp_path)
    peer._first_sync_done = True
    client = steward.client
    assert isinstance(client, AsyncMock)
    client.room_send.return_value = nio.RoomSendResponse("$route", room.room_id)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("healthy")),
    )
    requester = "@user:localhost"
    scope = GitHubPRScope("github", requester, "healthy", room.room_id, "$root", "1" * 64)
    earlier_policy = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}), scope)
    primary_policy = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), replace(scope, source_id="other"))
    managed = responder.matrix_id.full_id

    events = [
        PreparedIngress(
            sender,
            event_id,
            "Please route this",
            {
                "sender": sender,
                "event_id": event_id,
                "content": {
                    constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                    constants.ORIGINAL_SENDER_KEY: requester,
                    constants.TURN_RESTRICTIONS_KEY: policy.to_dict(),
                },
            },
        )
        for sender, event_id, policy in (
            (managed, "$earlier", earlier_policy),
            (managed if conflicting_scope else requester, "$primary", primary_policy),
        )
    ]
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, "$root", requester),
        [
            PendingEvent(event, room, steward._ingress_validator.classify(event, room_id=room.room_id))
            for event in events
        ],
        queues_other_run=lambda _: False,
    )
    assert turn.event.event_id == "$primary"
    expected = earlier_policy.derived() if conflicting_scope else earlier_policy
    target = MessageTarget.resolve(room.room_id, "$root", "$primary")
    envelope = steward._conversation_resolver.build_envelope(event=turn.event, facts=turn.facts, target=target)
    assert envelope.origin.restrictions == expected
    prepared = _PreparedTextDispatch(
        turn,
        turn.handled_turn,
        PreparedDispatch(requester, MessageContext(False, True, "$root", [], [], False), target, "$primary", envelope),
        0.0,
    )
    await steward._turn_dispatcher._execute_route_plan(prepared, {constants.TURN_RESTRICTIONS_KEY: {"denied": []}})

    wire = client.room_send.await_args.kwargs["content"]
    assert wire[constants.TURN_RESTRICTIONS_KEY] == expected.to_dict()
    route = _route_as_message(parsed_route(wire, sender=client.user_id))
    assert responder._ingress_validator.classify(route, room_id=room.room_id).origin.restrictions == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("room_mode", [False, True], ids=["thread-mode", "room-mode"])
@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "router-relayed"])
async def test_room_timeline_github_exception_stays_bound_to_wake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    room_mode: bool,
    relayed: bool,
) -> None:
    """Only a response in the wake's implicit thread may set up a CI watch."""
    steward, responder, _, room = _selective_router_recovery_runtime(tmp_path)
    requester = "@user:localhost"
    repos = ["org/repo"]
    webhook_env_name = "TEST_GITHUB_SECRET"
    responder.config.agents["healthy"].thread_mode = "room" if room_mode else "thread"
    responder.config.triggers.enabled = responder.config.triggers.reactive_enabled = True
    responder.config.triggers.event_sources["gh"] = GitHubEventSourceConfig(
        secret_env=webhook_env_name,
        allowed_repos=repos,
        subscribers=[requester],
    )
    scope = GitHubPRScope("gh", requester, "healthy", room.room_id, None, github_allowed_repos_digest(repos))
    wake = _router_readiness_event("$wake")
    wake.sender = wake.source["sender"] = responder.matrix_id.full_id
    wake.source["content"].update(
        {
            constants.SOURCE_KIND_KEY: REACTIVE_TRIGGER_SOURCE_KIND,
            constants.ORIGINAL_SENDER_KEY: requester,
            constants.TURN_RESTRICTIONS_KEY: TurnRestrictions(
                frozenset({AUTOMATION_WRITE_CAPABILITY}),
                scope,
            ).to_dict(),
        },
    )
    event = wake
    if relayed:
        client = steward.client
        assert isinstance(client, AsyncMock)
        client.room_send.return_value = nio.RoomSendResponse("$route", room.room_id)
        monkeypatch.setattr(
            "mindroom.router.relay.suggest_responder_for_message",
            AsyncMock(return_value=ResponderSelection("healthy")),
        )
        facts = steward.ingress_validator.classify(wake, room_id=room.room_id)
        await execute_router_relay(
            steward._turn_dispatcher.deps,
            room,
            wake,
            (),
            requester_user_id=requester,
            restrictions=facts.restrictions,
        )
        event = _route_as_message(parsed_route(client.room_send.await_args.kwargs["content"], sender=client.user_id))

    resolver = responder._conversation_resolver
    target = resolver.build_message_target(
        room_id=room.room_id,
        thread_id=EventInfo.from_event(event.source).thread_id,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    facts = responder.ingress_validator.classify(event, room_id=room.room_id)
    assert facts.restrictions.github_pr_scope == replace(scope, thread_id=wake.event_id)
    assert target.resolved_thread_id == (None if room_mode else wake.event_id)
    envelope = resolver.build_envelope(event=event, facts=facts, target=target)
    context = responder.tool_runtime_support.build_context(target, user_id=requester, source_envelope=envelope)
    assert context is not None
    refusal = check_turn_restrictions(
        context.turn_restrictions,
        function=toolkit_offers(TriggersTools(), "triggers_write"),
        arguments={"action": "watch_pr", "repo": repos[0], "number": 1},
        runtime_context=context,
    )
    assert (refusal is None) is not room_mode
