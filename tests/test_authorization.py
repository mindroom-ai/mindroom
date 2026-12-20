"""Tests for membership-based responder and authority checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import (
    ReplyMembershipPendingError,
    _ReplyAuthorizationDecision,
    _responder_reply_authorization,
    is_sender_allowed_for_agent_credential_management,
    is_sender_allowed_for_agent_reply_in_room,
    is_sender_allowed_for_entity_replies_in_room,
    is_sender_allowed_for_responder,
    responder_candidate_entities_from_cached_room,
    responder_candidate_entities_with_membership_refresh,
    sender_has_explicit_reply_access,
)
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.main import Config
from mindroom.requester_identity import is_platform_administrator
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    membership_config,
    membership_index,
    unresolved_membership_index,
)
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)

if TYPE_CHECKING:
    from pathlib import Path


def _allowed(
    sender_id: str,
    config: Config,
    memberships: AgentReplyMembershipIndex,
    *,
    room_id: str = "!current:example.com",
) -> bool:
    return is_sender_allowed_for_responder(
        sender_id,
        "talent",
        room_id,
        config,
        runtime_paths_for(config),
        memberships,
    )


def test_explicit_user_and_alias_can_use_responder(tmp_path: Path) -> None:
    """Static grants must resolve bridge aliases before matching."""
    config = membership_config(tmp_path, access={"users": ["@owner:example.com"]})
    config.authorization.aliases = {"@owner:example.com": ["@bridge-owner:example.com"]}
    memberships = AgentReplyMembershipIndex()

    assert _allowed("@owner:example.com", config, memberships)
    assert _allowed("@bridge-owner:example.com", config, memberships)
    assert sender_has_explicit_reply_access("@bridge-owner:example.com", "talent", config, runtime_paths_for(config))
    assert not _allowed("@outsider:example.com", config, memberships)


def test_explicit_user_glob_can_use_responder(tmp_path: Path) -> None:
    """Static responder grants must retain glob matching."""
    config = membership_config(tmp_path, access={"users": ["@partner_*:example.com"]})
    memberships = AgentReplyMembershipIndex()

    assert _allowed("@partner_42:example.com", config, memberships)
    assert not _allowed("@partner_42:other.example", config, memberships)


def test_administrator_bypasses_responder_policy(tmp_path: Path) -> None:
    """Platform administrators must be able to use every responder."""
    config = membership_config(tmp_path, administrators=["@admin:example.com"], access={"users": []})

    assert _allowed("@admin:example.com", config, AgentReplyMembershipIndex())
    assert is_platform_administrator("@admin:example.com", config, runtime_paths_for(config))


def test_bot_alias_cannot_inherit_human_authority(tmp_path: Path) -> None:
    """A configured bot alias must not become its canonical human principal."""
    human_id = "@owner:example.com"
    bot_id = "@bridgebot:example.com"
    config = membership_config(
        tmp_path,
        administrators=[human_id],
        access={"users": [human_id]},
        credential_managers=[human_id],
    )
    config.bot_accounts = [bot_id]
    config.authorization.aliases = {human_id: [bot_id]}

    assert not _allowed(bot_id, config, AgentReplyMembershipIndex())
    runtime_paths = runtime_paths_for(config)
    assert not is_platform_administrator(bot_id, config, runtime_paths)
    assert not is_sender_allowed_for_agent_credential_management(bot_id, "talent", config, runtime_paths)


def test_managed_entity_alias_cannot_inherit_human_administration(tmp_path: Path) -> None:
    """A managed entity alias must not inherit human control-plane authority."""
    human_id = "@owner:example.com"
    config = membership_config(
        tmp_path,
        administrators=[human_id],
        credential_managers=[human_id],
    )
    runtime_paths = runtime_paths_for(config)
    managed_id = entity_ids(config, runtime_paths)["talent"].full_id
    config.authorization.aliases = {human_id: [managed_id]}

    assert not is_platform_administrator(managed_id, config, runtime_paths)
    assert not is_sender_allowed_for_agent_credential_management(managed_id, "talent", config, runtime_paths)


@pytest.mark.asyncio
async def test_current_room_member_can_use_responder(tmp_path: Path) -> None:
    """Current-room membership must grant access only when explicitly enabled."""
    sender_id = "@member:example.com"
    config = membership_config(
        tmp_path,
        agent_rooms=["talent"],
        access={"current_room_members": True, "members_of_rooms": []},
    )
    memberships = await membership_index(config, {"talent": {sender_id}})

    assert _allowed(sender_id, config, memberships, room_id="!talent:example.com")
    assert not _allowed(sender_id, config, memberships, room_id="!other:example.com")

    # The sender has a current-room grant, but the responder listed for that room has not joined.
    paths = runtime_paths_for(config)
    room = nio.MatrixRoom("!talent:example.com", sender_id)
    room.add_member(sender_id, None, None)
    room.members_synced = True
    client = make_matrix_client_mock(user_id=sender_id)
    assert responder_candidate_entities_from_cached_room(room, sender_id, config, paths, memberships) == []
    assert (
        await responder_candidate_entities_with_membership_refresh(client, room, sender_id, config, paths, memberships)
        == []
    )


@pytest.mark.asyncio
async def test_grant_room_member_can_use_responder_elsewhere(tmp_path: Path) -> None:
    """A configured grant-room membership must authorize other conversation rooms."""
    sender_id = "@member:example.com"
    config = membership_config(
        tmp_path,
        agent_rooms=["grant"],
        access={"current_room_members": False, "members_of_rooms": ["grant"]},
    )
    memberships = await membership_index(config, {"grant": {sender_id}})

    assert _allowed(sender_id, config, memberships)


def test_unresolved_grant_room_fails_closed(tmp_path: Path) -> None:
    """An unresolved managed grant room must never authorize a sender."""
    config = membership_config(
        tmp_path,
        agent_rooms=["grant"],
        access={"members_of_rooms": ["grant"]},
    )

    assert not _allowed(
        "@member:example.com",
        config,
        unresolved_membership_index(config),
    )


@pytest.mark.asyncio
async def test_other_agent_account_needs_access_while_own_account_is_admitted(tmp_path: Path) -> None:
    """Another MindRoom account passes a responder's access like any requester, and its own account always does."""
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {
                    "talent": {"display_name": "Talent", "rooms": ["talent"]},
                    "scout": {"display_name": "Scout"},
                },
            },
        ),
        test_runtime_paths(tmp_path),
    )
    ids = entity_ids(config, runtime_paths_for(config))
    scout_id = ids["scout"].full_id
    router_id = ids["router"].full_id
    memberships = await membership_index(config, {"talent": {scout_id}})

    # The default access admits an agent account joined to one of the responder's rooms.
    assert _allowed(scout_id, config, memberships)
    assert not _allowed(router_id, config, memberships)

    config.agents["talent"].access = ResponderAccessConfig(members_of_rooms=[])
    assert _allowed(ids["talent"].full_id, config, memberships)
    assert not sender_has_explicit_reply_access(ids["talent"].full_id, "talent", config, runtime_paths_for(config))
    assert not _allowed(scout_id, config, memberships)

    config.agents["talent"].access = ResponderAccessConfig(members_of_rooms=[], users=[scout_id])
    assert _allowed(scout_id, config, memberships)
    assert not _allowed(router_id, config, memberships)


def test_responder_without_a_prepared_account_still_applies_its_grants(tmp_path: Path) -> None:
    """A responder whose Matrix account is not prepared yet must apply its grants instead of failing."""
    config = membership_config(tmp_path)
    config.agents["late"] = config.agents["talent"].model_copy(
        update={"access": ResponderAccessConfig(users=["@owner:example.com"])},
    )
    memberships = AgentReplyMembershipIndex()
    runtime_paths = runtime_paths_for(config)

    assert is_sender_allowed_for_responder("@owner:example.com", "late", None, config, runtime_paths, memberships)
    assert not is_sender_allowed_for_responder(
        "@outsider:example.com",
        "late",
        None,
        config,
        runtime_paths,
        memberships,
    )


def test_credential_authority_is_separate_from_conversation_access(tmp_path: Path) -> None:
    """Credential managers must not gain responder access and vice versa."""
    config = membership_config(
        tmp_path,
        access={"users": ["@member:example.com"]},
        credential_managers=["@manager:example.com"],
    )

    runtime_paths = runtime_paths_for(config)
    assert is_sender_allowed_for_agent_credential_management("@manager:example.com", "talent", config, runtime_paths)
    assert not _allowed("@manager:example.com", config, AgentReplyMembershipIndex())
    assert _allowed("@member:example.com", config, AgentReplyMembershipIndex())
    assert not is_sender_allowed_for_agent_credential_management("@member:example.com", "talent", config, runtime_paths)


def test_unknown_agent_credential_management_fails_closed(tmp_path: Path) -> None:
    """Credential checks for stale or unknown agent names must deny instead of raising."""
    config = membership_config(tmp_path, administrators=["@admin:example.com"])

    assert not is_sender_allowed_for_agent_credential_management(
        "@admin:example.com",
        "missing",
        config,
        runtime_paths_for(config),
    )


@pytest.mark.asyncio
async def test_room_reply_check_uses_same_responder_policy(tmp_path: Path) -> None:
    """Room-scoped reply checks must not apply a second authorization model."""
    sender_id = "@member:example.com"
    config = membership_config(
        tmp_path,
        agent_rooms=["talent"],
        access={"current_room_members": True, "members_of_rooms": []},
    )
    memberships = await membership_index(config, {"talent": {sender_id}})

    assert is_sender_allowed_for_agent_reply_in_room(
        sender_id,
        "talent",
        config,
        "!talent:example.com",
        runtime_paths_for(config),
        memberships,
    )


@pytest.mark.asyncio
async def test_relevant_membership_certainty_and_alternative_grants(tmp_path: Path) -> None:
    """Unrelated uncertainty cannot block proven grants or turn ready denials into retries."""
    config = membership_config(
        tmp_path,
        administrators=["@admin:example.com"],
        agent_rooms=["grant", "other"],
        access={"members_of_rooms": ["grant", "other"], "users": ["@owner*:example.com"]},
    )
    config.authorization.aliases = {"@owner:example.com": ["@bridge:example.com"]}
    paths = runtime_paths_for(config)
    index = await membership_index(config, {"grant": {"@member:example.com"}, "other": set()})
    index.mark_room_unready(
        config,
        paths,
        "!other:example.com",
        observer_user_id=OBSERVER_USER_ID,
        reason="refresh_failed",
    )
    for sender in (
        "@member:example.com",
        "@admin:example.com",
        "@owner:example.com",
        "@bridge:example.com",
        entity_ids(config, paths)["talent"].full_id,
    ):
        assert is_sender_allowed_for_agent_reply_in_room(
            sender,
            "talent",
            config,
            "!current:example.com",
            paths,
            index,
            require_resolved_membership=True,
        )
    with pytest.raises(ReplyMembershipPendingError):
        is_sender_allowed_for_agent_reply_in_room(
            "@outsider:example.com",
            "talent",
            config,
            "!current:example.com",
            paths,
            index,
            require_resolved_membership=True,
        )
    # Refresh a narrower relevant grant while an unrelated configured room is still unknown.
    config.agents["talent"].access = ResponderAccessConfig(members_of_rooms=["grant"])
    config.router.access = ResponderAccessConfig(members_of_rooms=["other"])
    index = await membership_index(config, {"grant": set(), "other": set()})
    index.mark_room_unready(
        config,
        paths,
        "!other:example.com",
        observer_user_id=OBSERVER_USER_ID,
        reason="refresh_failed",
    )
    assert (
        _responder_reply_authorization(
            "@outsider:example.com",
            "talent",
            "!current:example.com",
            config,
            paths,
            index,
        )
        is _ReplyAuthorizationDecision.DENIED
    )
    assert not is_sender_allowed_for_entity_replies_in_room(
        "@outsider:example.com",
        ("router", "talent"),
        config,
        "!current:example.com",
        paths,
        index,
        require_resolved_membership=True,
    )


@pytest.mark.asyncio
async def test_current_room_absence_differs_from_unknown_joined_rooms(tmp_path: Path) -> None:
    """A missing current room is denied only after authoritative joined-room discovery."""
    config = membership_config(
        tmp_path,
        agent_rooms=["other"],
        access={"current_room_members": True, "members_of_rooms": []},
    )
    paths = runtime_paths_for(config)
    index = await membership_index(config, {"other": set()})
    index.mark_room_unready(
        config,
        paths,
        "!other:example.com",
        observer_user_id=OBSERVER_USER_ID,
        reason="refresh_failed",
    )
    assert (
        _responder_reply_authorization(
            "@outsider:example.com",
            "talent",
            "!absent:example.com",
            config,
            paths,
            index,
        )
        is _ReplyAuthorizationDecision.DENIED
    )
    index.invalidate(config, reason="uncertain_sync_response")
    assert (
        _responder_reply_authorization(
            "@outsider:example.com",
            "talent",
            "!absent:example.com",
            config,
            paths,
            index,
        )
        is _ReplyAuthorizationDecision.PENDING
    )
    assert not _allowed("@outsider:example.com", config, index, room_id="!absent:example.com")


_NEWCOMER = "@newcomer:example.com"


def _join_event(user_id: str) -> nio.RoomMemberEvent:
    event = nio.RoomMemberEvent.from_dict(
        {
            "type": "m.room.member",
            "event_id": f"$join-{user_id}",
            "sender": user_id,
            "state_key": user_id,
            "origin_server_ts": 1,
            "content": {"membership": "join"},
        },
    )
    assert isinstance(event, nio.RoomMemberEvent)
    return event


def _room_seen_by_the_agent(*, newcomer_joined: bool = True) -> nio.MatrixRoom:
    """The answering agent's own synced room, which may already show the newcomer joined."""
    room = nio.MatrixRoom("!talent:example.com", "@talent:example.com")
    if newcomer_joined:
        room.add_member(_NEWCOMER, None, None)
    return room


def _newcomer_decision(
    config: Config,
    index: AgentReplyMembershipIndex,
    *,
    room_id: str = "!talent:example.com",
    newcomer_joined: bool = True,
) -> _ReplyAuthorizationDecision:
    return _responder_reply_authorization(
        _NEWCOMER,
        "talent",
        room_id,
        config,
        runtime_paths_for(config),
        index,
        observed_room=_room_seen_by_the_agent(newcomer_joined=newcomer_joined),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "access",
    [
        {"current_room_members": True, "members_of_rooms": []},
        None,  # the default: members of the agent's own rooms
    ],
)
async def test_newcomer_seen_joining_waits_for_the_router_to_apply_the_join(
    tmp_path: Path,
    access: dict[str, object] | None,
) -> None:
    """Bots sync independently, so a newcomer's first message can arrive before the router applies the join."""
    config = membership_config(tmp_path, agent_rooms=["talent"], access=access)
    paths = runtime_paths_for(config)
    index = await membership_index(config, {"talent": set()})

    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING
    with pytest.raises(ReplyMembershipPendingError):
        is_sender_allowed_for_agent_reply_in_room(
            _NEWCOMER,
            "talent",
            config,
            "!talent:example.com",
            paths,
            index,
            require_resolved_membership=True,
            observed_room=_room_seen_by_the_agent(),
        )

    index.apply_member_event(config, "!talent:example.com", _join_event(_NEWCOMER), control_user_id=OBSERVER_USER_ID)

    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.ALLOWED


@pytest.mark.asyncio
async def test_a_sender_the_answering_bot_has_not_seen_join_is_denied_at_once(tmp_path: Path) -> None:
    """Only this bot's own view of the join can defer a denial; the snapshot remains the only grant."""
    config = membership_config(tmp_path, agent_rooms=["talent"])
    index = await membership_index(config, {"talent": set()})

    assert _newcomer_decision(config, index, newcomer_joined=False) is _ReplyAuthorizationDecision.DENIED


@pytest.mark.asyncio
async def test_joins_in_other_rooms_never_defer_a_denial(tmp_path: Path) -> None:
    """A grant room elsewhere, or a room the router does not track, has no same-room join to wait for."""
    config = membership_config(
        tmp_path,
        agent_rooms=["talent", "grant"],
        access={"current_room_members": False, "members_of_rooms": ["grant"]},
    )
    index = await membership_index(config, {"grant": set(), "talent": set()})

    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.DENIED
    assert _newcomer_decision(config, index, room_id="!untracked:example.com") is _ReplyAuthorizationDecision.DENIED


@pytest.mark.asyncio
async def test_waiting_for_a_join_is_bounded_and_a_later_join_waits_afresh(tmp_path: Path) -> None:
    """A join the router never applies must not stall the room's lane, and a finished wait does not linger."""
    config = membership_config(tmp_path, agent_rooms=["talent"])
    now = [1_000.0]
    index = await membership_index(config, {"talent": set()}, clock=lambda: now[0])

    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING
    now[0] += 14.0
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING
    now[0] += 2.0
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.DENIED
    now[0] += 30.0
    other = "@other:example.com"
    assert index.awaits_observer_join(  # an unrelated wait starting now cannot hand the expired one a fresh grace
        other,
        "!talent:example.com",
        frozenset({other}),
        room_keys=["talent"],
        current_room=False,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.DENIED

    now[0] += 60.0  # long after: a new join of the same person gets its own wait
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING


@pytest.mark.asyncio
async def test_seeing_the_sender_leave_resets_their_wait(tmp_path: Path) -> None:
    """Once this bot's roster drops the sender, their next join is a new one and waits afresh."""
    config = membership_config(tmp_path, agent_rooms=["talent"])
    now = [1_000.0]
    index = await membership_index(config, {"talent": set()}, clock=lambda: now[0])

    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING
    now[0] += 20.0
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.DENIED
    assert _newcomer_decision(config, index, newcomer_joined=False) is _ReplyAuthorizationDecision.DENIED
    assert _newcomer_decision(config, index) is _ReplyAuthorizationDecision.PENDING
