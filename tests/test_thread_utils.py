"""Tests for canonical human participation in thread history and mention checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import mindroom.thread_utils
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.constants import (
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
    TEAM_MEMBERS_CONTENT_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.execution_preparation import _has_nothing_to_read
from mindroom.matrix_content_keys import (
    MEMBER_NOTIFICATION_CONTENT_KEY,
    NON_TURN_META_NOTICE_CONTENT_KEYS,
    THREAD_SUMMARY_CONTENT_KEY,
    TODO_POKE_CONTENT_KEY,
)
from mindroom.requester_identity import is_human_requester_id
from mindroom.thread_auto_reopen import extract_auto_reopen_reply
from mindroom.thread_utils import (
    analyze_message_mentions,
    decide_agent_response,
    get_agents_in_thread,
    get_last_thread_responder,
    has_multiple_non_agent_users_in_thread,
    thread_participation_messages,
)
from tests.access_schema_support import with_responder_access
from tests.authorization_helpers import isolated_membership_index
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.turn_mocks import create_mock_room, make_visible_message

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from mindroom.entity_resolution import EntityIdentityRegistry


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Create persisted identities and two humans with bridge aliases."""
    result = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            bot_accounts=["@bridgebot:localhost"],
            mindroom_user=MindRoomUserConfig(username="internal_account"),
        ),
        test_runtime_paths(tmp_path),
    )
    result.authorization.aliases = {
        "@alice:localhost": ["@bridge_alice:localhost", "@other_alice:localhost"],
        "@bob:localhost": ["@bridge_bob:localhost"],
    }
    return result


@pytest.mark.parametrize(
    ("history_senders", "current_sender_id", "expected"),
    [
        (["@bridge_alice:localhost"], "@alice:localhost", False),
        (["@alice:localhost"], "@bridge_alice:localhost", False),
        (["@bridge_alice:localhost"], "@other_alice:localhost", False),
        (["@alice:localhost", "@bridge_alice:localhost", "@other_alice:localhost"], None, False),
        (["@bridge_alice:localhost"], "@bob:localhost", True),
        (["@bridge_alice:localhost", "@bridge_bob:localhost"], None, True),
        ([], "@bridge_alice:localhost", False),
    ],
)
def test_thread_counts_unique_human_identities(
    config: Config,
    history_senders: list[str],
    current_sender_id: str | None,
    *,
    expected: bool,
) -> None:
    """A human's bridge aliases count once without rewriting message provenance."""
    history = [make_visible_message(sender=sender, body="hello") for sender in history_senders]

    assert (
        has_multiple_non_agent_users_in_thread(
            history,
            config,
            runtime_paths_for(config),
            current_sender_id=current_sender_id,
        )
        is expected
    )
    assert [message.sender for message in history] == history_senders


@pytest.mark.parametrize(
    "nonhuman_sender",
    ["@bridgebot:localhost", "@mindroom_helper:localhost", "@mindroom_router:localhost", "@internal_account:localhost"],
)
@pytest.mark.parametrize("as_current_sender", [False, True])
def test_nonhuman_aliases_do_not_count_as_human_participants(
    config: Config,
    nonhuman_sender: str,
    *,
    as_current_sender: bool,
) -> None:
    """Bot and managed agent aliases cannot create a second human identity."""
    config.authorization.aliases = {"@alice:localhost": [nonhuman_sender]}
    history_sender = "@bob:localhost" if as_current_sender else nonhuman_sender
    current_sender = nonhuman_sender if as_current_sender else "@bob:localhost"

    assert not has_multiple_non_agent_users_in_thread(
        [make_visible_message(sender=history_sender)],
        config,
        runtime_paths_for(config),
        current_sender_id=current_sender,
    )


@pytest.mark.parametrize("canonical_id", ["@bridgebot:localhost", "@mindroom_helper:localhost"])
def test_human_aliases_cannot_merge_into_nonhuman_identity(config: Config, canonical_id: str) -> None:
    """An invalid alias target cannot hide two distinct human participants."""
    config.authorization.aliases = {canonical_id: ["@alice:localhost", "@bob:localhost"]}

    assert has_multiple_non_agent_users_in_thread(
        [make_visible_message(sender="@alice:localhost"), make_visible_message(sender="@bob:localhost")],
        config,
        runtime_paths_for(config),
    )


@pytest.mark.parametrize("sender", ["@internal_account:localhost", "@renamed_internal:localhost"])
def test_internal_account_excludes_persisted_and_configured_identity(config: Config, sender: str) -> None:
    """Internal identity remains nonhuman when configuration differs from persisted account."""
    config.mindroom_user = MindRoomUserConfig(username="renamed_internal")
    assert not has_multiple_non_agent_users_in_thread(
        [make_visible_message(sender=sender)],
        config,
        runtime_paths_for(config),
        current_sender_id="@alice:localhost",
    )


@pytest.mark.parametrize(
    "content",
    [
        {"body": "/model fast"},
        {"body": "!help"},
        {"body": "/compact"},
        {"body": "!unknown_cmd"},
        {"body": "@helper /model fast", "m.mentions": {"user_ids": ["@mindroom_helper:localhost"]}},
        {"body": "🎤 /help", "msgtype": "m.emote"},
        {"body": "/goal"},
        {"body": "!goal"},
        {"body": "/model fast", SOURCE_KIND_KEY: "schedule"},
    ],
)
def test_command_only_sender_does_not_make_a_thread_multi_human(config: Config, content: dict[str, object]) -> None:
    """Commands, including bare goal usage and commands with forged provenance, are not conversation."""
    history = [make_visible_message(sender="@bob:localhost", content=content)]

    assert not has_multiple_non_agent_users_in_thread(
        history,
        config,
        runtime_paths_for(config),
        current_sender_id="@alice:localhost",
    )


@pytest.mark.parametrize("follow_up", ["The handbook is up to date.", "/goal investigate issue"])
def test_command_sender_counts_once_they_contribute_to_conversation(
    config: Config,
    mocker: MockerFixture,
    follow_up: str,
) -> None:
    """Skipping commands does not discard later conversation or reclassify the sender."""
    classify = mocker.spy(mindroom.thread_utils, "is_human_requester_id")
    resolve_alias = mocker.spy(mindroom.thread_utils, "resolve_human_requester_alias")
    history = [
        make_visible_message(sender="@bridge_bob:localhost", body=body) for body in ("/model fast", "!help", follow_up)
    ]

    assert has_multiple_non_agent_users_in_thread(
        history,
        config,
        runtime_paths_for(config),
        current_sender_id="@alice:localhost",
    )
    assert [call.args[0] for call in classify.call_args_list] == ["@alice:localhost", "@bridge_bob:localhost"]
    assert [call.args[0] for call in resolve_alias.call_args_list] == ["@alice:localhost", "@bridge_bob:localhost"]


@pytest.mark.parametrize(
    "content",
    [
        {"body": "/help.png", "msgtype": "m.image"},
        {"body": "/help", "msgtype": "m.image"},
        {"body": "/help", "msgtype": "m.notice"},
        {"body": "/unknown_cmd"},
    ],
)
def test_messages_ingress_does_not_parse_as_commands_count_as_conversation(
    config: Config,
    content: dict[str, object],
) -> None:
    """Media, notices, and unknown slash text count even when they look like commands."""
    assert has_multiple_non_agent_users_in_thread(
        [make_visible_message(sender="@bob:localhost", content=content)],
        config,
        runtime_paths_for(config),
        current_sender_id="@alice:localhost",
    )


def test_message_aimed_only_at_the_owner_counts_as_conversation(config: Config) -> None:
    """Command text addressed only to the owner is not a command for the agents."""
    paths = runtime_paths_for(config)
    owner = entity_ids(config, paths)[ROUTER_AGENT_NAME].full_id
    content = {"body": "/model fast", "m.mentions": {"user_ids": [owner]}}

    assert has_multiple_non_agent_users_in_thread(
        [make_visible_message(sender="@bob:localhost", content=content)],
        config,
        paths,
        current_sender_id="@alice:localhost",
    )


def test_long_thread_classifies_each_sender_once(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Classification runs per distinct sender, not per message, so long threads stay cheap."""
    classified: list[str] = []
    classify = is_human_requester_id

    def counting_classify(user_id: str, *args: object) -> bool:
        classified.append(user_id)
        return classify(user_id, *args)

    monkeypatch.setattr(mindroom.thread_utils, "is_human_requester_id", counting_classify)
    history = [
        make_visible_message(sender=sender)
        for _ in range(400)
        for sender in ("@alice:localhost", "@mindroom_helper:localhost")
    ]

    assert not has_multiple_non_agent_users_in_thread(
        history,
        config,
        runtime_paths_for(config),
        current_sender_id="@alice:localhost",
    )
    assert classified == ["@alice:localhost", "@mindroom_helper:localhost"]


@pytest.mark.parametrize("mention_field", ["m.mentions", "formatted_body"])
def test_mention_check_builds_registry_once_and_caps_mentioned_ids(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    mention_field: str,
) -> None:
    """One registry classifies every mentioned ID, and IDs past the cap are not considered."""
    builds = 0
    build_registry = entity_identity_registry

    def counting_build_registry(*args: object) -> EntityIdentityRegistry:
        nonlocal builds
        builds += 1
        return build_registry(*args)

    monkeypatch.setattr(mindroom.thread_utils, "entity_identity_registry", counting_build_registry)
    user_ids = [f"@user{i}:localhost" for i in range(mindroom.thread_utils._MAX_MENTIONED_USER_IDS)]
    user_ids.append("@mindroom_helper:localhost")
    content: dict[str, object] = {"body": "hi"}
    if mention_field == "m.mentions":
        content["m.mentions"] = {"user_ids": user_ids}
    else:
        content["formatted_body"] = "".join(f'<a href="https://matrix.to/#/{uid}">x</a>' for uid in user_ids)

    mentions = analyze_message_mentions(
        {"content": content},
        None,
        config,
        runtime_paths_for(config),
        room=create_mock_room(config=config),
    )

    assert builds == 1
    assert mentions.mentioned_agents == []


def test_participation_and_last_responder_use_only_real_managed_replies(tmp_path: Path) -> None:
    """Notices, relays and forged provenance never create participants or displace the last real answer."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name) for name in ("ops", "fin", "maya")}),
        paths,
    )
    ids = entity_identity_registry(config, paths).current_ids
    history = [
        make_visible_message(sender="@alice:localhost", content={TEAM_MEMBERS_CONTENT_KEY: ["maya"]}),
        make_visible_message(sender=ids["ops"].full_id, body="Sketch one"),
        make_visible_message(
            sender=ids["ops"].full_id,
            content={
                "msgtype": "m.notice",
                "body": "Joint feedback",
                TEAM_MEMBERS_CONTENT_KEY: ["ops", "fin", "fin", "missing"],
            },
        ),
        *(
            make_visible_message(sender=ids["maya"].full_id, content={"body": "not a reply", **metadata})
            for metadata in (
                {SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND},
                *(
                    {key: True}
                    for key in (
                        THREAD_SUMMARY_CONTENT_KEY,
                        *NON_TURN_META_NOTICE_CONTENT_KEYS,
                        VOICE_TRANSCRIPT_KEY,
                        VISIBLE_ROUTER_VOICE_ECHO_KEY,
                        TODO_POKE_CONTENT_KEY,
                    )
                ),
            )
        ),
    ]
    assert get_agents_in_thread(history, config, paths) == [ids["ops"], ids["fin"]]
    assert get_last_thread_responder(history, config, paths) == ("ops", "fin")
    assert get_last_thread_responder(history, config, paths, eligible_agent_names={"fin"}) == "fin"
    assert get_last_thread_responder(history, config, paths, eligible_agent_names={"maya"}) is None


@pytest.mark.parametrize("managed", [True, False], ids=["local", "remote"])
@pytest.mark.parametrize("marker", [True, False, 1], ids=["true", "false", "integer"])
def test_only_member_notifications_are_excluded_from_thread_participation(
    config: Config,
    *,
    managed: bool,
    marker: object,
) -> None:
    """A notification stays readable without adding a speaker who could stop the helper answering a follow-up."""
    paths = runtime_paths_for(config)
    alice = "@alice:localhost"
    config.agents["poster"] = AgentConfig(display_name="Poster")
    with_responder_access(config, "helper", users=[alice])
    ids = entity_ids(config, paths)
    registry = entity_identity_registry(config, paths)
    post = make_visible_message(
        sender=ids["poster"].full_id if managed else "@mindroom_poster:example.org",
        body="Build finished",
        content={"msgtype": "m.text", MEMBER_NOTIFICATION_CONTENT_KEY: marker},
    )
    history = [make_visible_message(sender=ids["helper"].full_id, body="Here is the plan."), post]
    assert not _has_nothing_to_read(post)
    participants = [message for message, _, _ in thread_participation_messages(history, config, registry)]
    assert (post in participants) is (marker is not True)
    assert has_multiple_non_agent_users_in_thread(history, config, paths, current_sender_id=alice) is (
        not managed and marker is not True
    )

    decision = decide_agent_response(
        "helper",
        am_i_mentioned=False,
        is_thread=True,
        room=create_mock_room(config=config),
        thread_history=history,
        config=config,
        runtime_paths=paths,
        membership_index=isolated_membership_index(),
        sender_id=alice,
        available_responders_in_room=[ids["helper"], ids["poster"]],
    )
    assert decision.should_respond is (marker is True)


@pytest.mark.parametrize(
    "sender",
    ["@mindroom_poster:localhost", "@mindroom_poster:example.org"],
    ids=["local", "remote"],
)
@pytest.mark.parametrize("marker", [True, False, 1, "true"], ids=["true", "false", "integer", "string"])
def test_only_member_notifications_skip_thread_reopen_regardless_of_sender(sender: str, marker: object) -> None:
    """A notification cannot reopen a resolved thread, even from a sender the deployment does not manage."""
    source = {
        "type": "m.room.message",
        "event_id": "$post",
        "sender": sender,
        "origin_server_ts": 1000,
        "content": {
            "msgtype": "m.text",
            "body": "Build finished",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$root"},
            MEMBER_NOTIFICATION_CONTENT_KEY: marker,
        },
    }
    reply = extract_auto_reopen_reply(source, sender_is_managed=lambda user_id: user_id == "@mindroom_poster:localhost")
    assert reply == (None if marker is True else ("$root", "$post", 1000))
