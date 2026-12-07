"""Tests for agent self-managed room membership.

With the new self-managing agent pattern, agents handle their own room
memberships. This test module verifies that behavior.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path  # noqa: TC003
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import nio
import pytest
from nio.durable.transport import HttpError
from structlog.testing import capture_logs

from mindroom import background_tasks, bot_room_lifecycle
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.bot_room_lifecycle import BotRoomLifecycle, BotRoomLifecycleDeps
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import RouterConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal.models import DepartureSource, RoomMembershipPosition
from mindroom.hooks.matrix_admin import build_hook_matrix_admin
from mindroom.logging_config import get_logger
from mindroom.matrix import client_room_admin, invited_rooms_store
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.client_room_admin import RoomJoinOutcome, invite_to_room
from mindroom.matrix.event_types import MINDROOM_SERVER_EVENT_TYPE
from mindroom.matrix.invited_rooms_store import (
    invited_rooms_path,
    is_inviter_allowed,
    load_pending_room_invites,
    pending_room_invites_path,
    read_invited_rooms,
    remember_invited_room,
    should_accept_invites,
)
from mindroom.matrix.room_cleanup import cleanup_all_orphaned_bots
from mindroom.matrix.sync_continuity import SyncContinuityStore
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.thread_snooze_runtime import ThreadSnoozeRuntimeCoordinator
from mindroom.thread_summary import notices
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.tool_system.worker_routing import agent_state_root_path
from tests.access_schema_support import joined_members_response, member_event
from tests.bot_helpers import make_test_agent_bot
from tests.conftest import (
    SETTLE_TIMEOUT_SECONDS,
    TEST_PASSWORD,
    bind_runtime_paths,
    install_runtime_journal_support,
    install_send_response_mock,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.identity_helpers import entity_ids
from tests.journal_helpers import membership_position
from tests.journal_membership_helpers import admit_room_membership
from tests.runtime_fakes import ready_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable


_DURABLE_MEMBERSHIP_GATEWAY = AgentBot.change_local_membership


@pytest.fixture(autouse=True)
def _membership_transport_for_invite_business_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep invite policy fixtures on their mocked Matrix transport."""

    async def change_membership(
        bot: AgentBot,
        room_id: str,
        target_membership: str,
        *,
        is_authorized: Callable[[], bool] | None = None,
        on_http_error: Callable[[HttpError], None] | None = None,  # noqa: ARG001 - fake only returns an outcome
    ) -> bool:
        client = bot.client
        assert client is not None
        if target_membership == "join":
            position = await bot.journal_principal().ingestion_membership_position(room_id)
            if is_authorized is not None and not is_authorized():
                return False
            client_rooms = client.rooms
            if (
                isinstance(client_rooms, dict)
                and room_id in client_rooms
                and (position is None or position.membership == "join")
            ):
                await admit_room_membership(bot.journal_principal(), room_id, "join")
                return True
            joined = await client_room_admin.join_room(client, room_id)
            if joined is RoomJoinOutcome.JOINED:
                client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
                if isinstance(client.invited_rooms, dict):
                    client.invited_rooms.pop(room_id, None)
                await admit_room_membership(bot.journal_principal(), room_id, "join")
                return True
            return False
        assert target_membership == "leave"
        left = await client_room_admin.leave_room(client, room_id)
        if left:
            await admit_room_membership(bot.journal_principal(), room_id, "leave", source=DepartureSource.LOCAL)
        return left

    monkeypatch.setattr(AgentBot, "change_local_membership", change_membership)


def _invited_rooms_path(config: Config, agent_name: str) -> Path:
    return invited_rooms_path(runtime_paths_for(config), agent_name)


def _pending_room_invites(config: Config, agent_name: str) -> dict[str, str]:
    path = pending_room_invites_path(runtime_paths_for(config), agent_name)
    return load_pending_room_invites(path)


def _cache_current_invite(bot: AgentBot, room_id: str, sender: str) -> nio.MatrixInvitedRoom:
    """Mirror nio's current-invite cache before delivering its callback."""
    client = bot.client
    assert client is not None
    invited_rooms = client.invited_rooms
    if not isinstance(invited_rooms, dict):
        invited_rooms = {}
    current_room = invited_rooms.get(room_id)
    if not isinstance(current_room, nio.MatrixInvitedRoom):
        current_room = nio.MatrixInvitedRoom(room_id, bot.agent_user.user_id)
        invited_rooms[room_id] = current_room
    current_room.inviter = sender
    client.invited_rooms = invited_rooms
    return current_room


async def _handle_invite(bot: AgentBot, room: nio.MatrixRoom, event: nio.InviteEvent) -> None:
    current_room = _cache_current_invite(bot, room.room_id, event.sender)
    await bot._room_lifecycle._record_pending_room_invite(room.room_id, event.sender)
    await bot._room_lifecycle._handle_recorded_invite(current_room, event.sender)


def _router_user() -> AgentMatrixUser:
    return AgentMatrixUser(
        agent_name=ROUTER_AGENT_NAME,
        user_id="@mindroom_router:localhost",
        display_name="Router",
        password=TEST_PASSWORD,
    )


_INVITEE = "invitee"


def _invitee_user() -> AgentMatrixUser:
    """Return the account of an agent that accepts invites; the owner account accepts none."""
    return AgentMatrixUser(
        agent_name=_INVITEE,
        user_id="@mindroom_invitee:localhost",
        display_name="Invitee",
        password=TEST_PASSWORD,
    )


def _invitee_config(tmp_path: Path) -> Config:
    return bind_runtime_paths(
        Config(agents={_INVITEE: AgentConfig(display_name="Invitee")}),
        test_runtime_paths(tmp_path),
    )


def _invitee_bot(tmp_path: Path) -> tuple[Config, AgentBot]:
    """Return a journal-backed bot for an agent that accepts invites, and its config."""
    config = _invitee_config(tmp_path)
    bot = make_test_agent_bot(agent_user=_invitee_user(), config=config, runtime_paths=runtime_paths_for(config))
    install_runtime_journal_support(bot)
    return config, bot


def _current_invite(room_id: str, inviter: str) -> nio.MatrixInvitedRoom:
    """Return the invitee's current invitation to a room, as nio caches it."""
    room = nio.MatrixInvitedRoom(room_id, _invitee_user().user_id)
    room.inviter = inviter
    return room


def _invitee_room_lifecycle(
    config: Config,
    change_membership: AsyncMock,
    *,
    current_invite: nio.MatrixInvitedRoom | None = None,
) -> BotRoomLifecycle:
    """Return the invitee's room lifecycle on fakes, where invite work that starts joins through `change_membership`."""
    client = make_matrix_client_mock(user_id=_invitee_user().user_id)
    client.rooms = {}
    if current_invite is not None:
        client.invited_rooms[current_invite.room_id] = current_invite
    runtime_paths = runtime_paths_for(config)
    return BotRoomLifecycle(
        BotRoomLifecycleDeps(
            agent_name=_INVITEE,
            agent_user=_invitee_user(),
            runtime=SimpleNamespace(client=client, config=config, agent_reply_memberships=MagicMock()),
            runtime_paths=runtime_paths,
            continuity_store=SyncContinuityStore(runtime_paths.storage_root, _INVITEE),
            get_logger=lambda: get_logger("tests.room_invites"),
            get_configured_rooms=list,
            get_retained_room_ids=set,
            get_cleanup_exclusions=AsyncMock(return_value=set()),
            send_response=AsyncMock(return_value=None),
            change_membership=change_membership,
            admit_response=MagicMock(),
            on_configured_room_joined=AsyncMock(),
            on_room_joined=AsyncMock(),
            publish_server_state=AsyncMock(),
            get_conversation_reader=MagicMock(),
            get_agent_bot=lambda _name: None,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusals", "members"), [(1, {"@alice:localhost"}), (4, None)])
async def test_member_lookup_raced_by_a_membership_change_is_read_again_then_counts_as_a_failed_fetch(
    monkeypatch: pytest.MonkeyPatch,
    refusals: int,
    members: set[str] | None,
) -> None:
    """A member list that went stale mid-lookup is read again, and counts as a failed fetch once every read did.

    A config reload's room setup then skips the room instead of aborting.
    """
    monkeypatch.setattr("mindroom.matrix.joined_members._RETRY_DELAYS_SECONDS", (0.0, 0.0, 0.0))
    client = MagicMock(spec=nio.AsyncClient)
    client.joined_members = AsyncMock(
        side_effect=[
            *(nio.LocalProtocolError("room membership changed during lookup") for _ in range(refusals)),
            joined_members_response("!room:localhost", "@alice:localhost"),
        ],
    )

    assert await client_room_admin.get_room_members(client, "!room:localhost") == members
    assert client.joined_members.await_count == min(refusals + 1, 4)


@pytest.mark.parametrize(
    ("policy", "sender_id", "expected"),
    [
        (True, "@anyone:anywhere.example", True),
        (False, "@owner:example.com", False),
        ([], "@owner:example.com", False),
        (["@owner:example.com"], "@owner:example.com", True),
        (["@*:trusted.example.com"], "@member:trusted.example.com", True),
        (["@owner:example.com"], "@outsider:example.com", False),
    ],
)
def test_invitation_policy_is_independent_for_every_responder(
    tmp_path: Path,
    policy: bool | list[str],
    sender_id: str,
    expected: bool,
) -> None:
    """The dedicated invite policy must decide joins without responder access."""
    config = bind_runtime_paths(
        Config(
            agents={
                "research": AgentConfig(
                    display_name="Research",
                    accept_invites=policy,
                ),
            },
            teams={
                "reviewers": TeamConfig(
                    display_name="Reviewers",
                    role="Review work",
                    agents=["research"],
                    accept_invites=policy,
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    assert is_inviter_allowed(config, runtime_paths, ROUTER_AGENT_NAME, sender_id) is False
    assert is_inviter_allowed(config, runtime_paths, "research", sender_id) is expected
    assert is_inviter_allowed(config, runtime_paths, "reviewers", sender_id) is expected
    assert should_accept_invites(config, ROUTER_AGENT_NAME) is False
    assert should_accept_invites(config, "research") is bool(policy)
    assert should_accept_invites(config, "reviewers") is bool(policy)


def test_invitation_policy_resolves_aliases_before_matching(tmp_path: Path) -> None:
    """An inviter alias must match the same canonical pattern as conversation access."""
    config = bind_runtime_paths(
        Config(
            agents={
                "research": AgentConfig(
                    display_name="Research",
                    accept_invites=["@owner:example.com"],
                ),
            },
            teams={
                "reviewers": TeamConfig(
                    display_name="Reviewers",
                    role="Review work",
                    agents=["research"],
                    accept_invites=["@owner:example.com"],
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    config.authorization.aliases = {"@owner:example.com": ["@bridge-owner:example.com"]}
    runtime_paths = runtime_paths_for(config)
    entity_ids(config, runtime_paths)
    assert is_inviter_allowed(config, runtime_paths, "research", "@bridge-owner:example.com") is True
    assert is_inviter_allowed(config, runtime_paths, "reviewers", "@bridge-owner:example.com") is True


def test_invitation_policy_does_not_resolve_configured_bot_alias(tmp_path: Path) -> None:
    """A configured bot alias must not inherit a human invitation grant."""
    human_id = "@owner:example.com"
    bot_id = "@bridgebot:example.com"
    config = bind_runtime_paths(
        Config(
            agents={_INVITEE: AgentConfig(display_name="Invitee", accept_invites=[human_id])},
            bot_accounts=[bot_id],
        ),
        test_runtime_paths(tmp_path),
    )
    config.authorization.aliases = {human_id: [bot_id]}

    assert is_inviter_allowed(config, runtime_paths_for(config), _INVITEE, bot_id) is False


def _live_invite_scenario(
    tmp_path: Path,
    *,
    room_id: str = "!invited:localhost",
    sender_id: str = "@owner:localhost",
) -> tuple[Config, AgentBot, nio.MatrixInvitedRoom, nio.InviteMemberEvent]:
    """Build one fresh invitation scenario for an agent that accepts invites."""
    config = bind_runtime_paths(
        Config(
            agents={
                _INVITEE: AgentConfig(
                    display_name="Invitee",
                    access=ResponderAccessConfig(current_room_members=True),
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_invitee_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.rooms = {}
    room = nio.MatrixInvitedRoom(room_id, bot.agent_user.user_id)
    room.inviter = sender_id
    bot.client.invited_rooms = {room_id: room}
    event = nio.InviteEvent.parse_event(
        {
            "type": "m.room.member",
            "sender": sender_id,
            "state_key": bot.agent_user.user_id,
            "content": {"membership": "invite"},
        },
    )
    assert isinstance(event, nio.InviteMemberEvent)
    return config, bot, room, event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "sender_id", "accepted"),
    [
        (["@owner:localhost"], "@owner:localhost", True),
        (["@*:localhost"], "@owner:localhost", True),
        (["@other:localhost"], "@owner:localhost", False),
        ([], "@owner:localhost", False),
    ],
)
async def test_invitation_list_controls_join(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    policy: list[str],
    sender_id: str,
    accepted: bool,
) -> None:
    """The room lifecycle must enforce an agent's dedicated inviter patterns."""
    config, bot, room, event = _live_invite_scenario(tmp_path, sender_id=sender_id)
    config.agents[_INVITEE].accept_invites = policy
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    await _handle_invite(bot, room, event)

    if accepted:
        join_room.assert_awaited_once_with(bot.client, room.room_id)
        assert bot._room_lifecycle.invited_room_ids() == {room.room_id}
    else:
        join_room.assert_not_awaited()
        assert bot._room_lifecycle.invited_room_ids() == set()


@pytest.mark.asyncio
async def test_invitation_list_uses_current_inviter_at_join_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A replacement invite must own authorization before the join starts."""
    allowed_sender = "@owner:localhost"
    replacement_sender = "@outsider:localhost"
    config, bot, room, event = _live_invite_scenario(tmp_path, sender_id=allowed_sender)
    config.agents[_INVITEE].accept_invites = [allowed_sender]
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    update_join_fences = bot._sync_continuity_store.update_join_fences
    fence_started = threading.Event()
    release_fence = threading.Event()

    def block_fence_persistence(
        *,
        add: tuple[str, ...] = (),
        remove: tuple[str, ...] = (),
        retain: tuple[str, ...] | None = None,
    ) -> object:
        if add:
            fence_started.set()
            assert release_fence.wait(timeout=2)
        return update_join_fences(add=add, remove=remove, retain=retain)

    monkeypatch.setattr(bot._sync_continuity_store, "update_join_fences", block_fence_persistence)
    task = asyncio.create_task(_handle_invite(bot, room, event))
    try:
        assert await asyncio.to_thread(fence_started.wait, 2)
        room.inviter = replacement_sender
        await bot._room_lifecycle._record_pending_room_invite(room.room_id, replacement_sender)
    finally:
        release_fence.set()

    await task

    join_room.assert_not_awaited()
    assert _pending_room_invites(config, _INVITEE) == {
        room.room_id: replacement_sender,
    }
    assert not bot._room_lifecycle.decrypt_notice_is_fenced(room.room_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("protection", ["none", "configured", "contact"])
async def test_direct_invite_join_rechecks_policy_after_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protection: str,
) -> None:
    """A revoked in-flight direct invite keeps the room only if it gains independent authority."""
    config = _invitee_config(tmp_path)
    room_id, sender = "!invited:localhost", "@owner:localhost"
    room = _current_invite(room_id, sender)
    reloaded = config.model_copy(deep=True)
    reloaded.agents[_INVITEE].accept_invites = False
    if protection == "configured":
        reloaded.agents[_INVITEE].rooms = [room_id]

    async def change_membership(
        room_id: str,
        target: str,
        *,
        is_authorized: Callable[[], bool] | None = None,
    ) -> bool:
        if target == "join":
            assert is_authorized is not None
            assert is_authorized()
            monkeypatch.setattr(lifecycle.deps.runtime, "config", reloaded)
            client.invited_rooms.pop(room_id)
            client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
        else:
            assert target == "leave"
            del client.rooms[room_id]
        return True

    membership = AsyncMock(side_effect=change_membership)
    lifecycle = _invitee_room_lifecycle(config, membership, current_invite=room)
    client = lifecycle._client()
    lifecycle.deps = replace(
        lifecycle.deps,
        get_configured_rooms=lambda: lifecycle.deps.runtime.config.agents[_INVITEE].rooms,
    )
    if protection == "contact":
        is_contact_room = AsyncMock(side_effect=lambda _: lifecycle.deps.runtime.config is reloaded)
        monkeypatch.setattr(lifecycle, "_is_contact_room", is_contact_room)
    notice = AsyncMock()
    monkeypatch.setattr(lifecycle, "_send_managed_room_notice", notice)

    await lifecycle._record_pending_room_invite(room_id, sender)
    await lifecycle._handle_recorded_invite(room, sender)

    expected = ["join", "leave"] if protection == "none" else ["join"]
    assert [args[1] for args, _ in membership.await_args_list] == expected
    assert (room_id in client.rooms) is (protection != "none")
    notice.assert_not_awaited()
    if protection == "configured":
        lifecycle.deps.on_room_joined.assert_awaited_once_with(room_id)
    else:
        lifecycle.deps.on_room_joined.assert_not_awaited()
    assert _pending_room_invites(config, _INVITEE) == {}
    monkeypatch.setattr(lifecycle.deps.runtime, "config", config)
    assert not lifecycle.invited_room_ids()


@pytest.mark.asyncio
async def test_authoritative_departure_revokes_current_invite_before_join(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A leave observed while invite fencing is pending must prevent the join from starting."""
    config, bot, room, event = _live_invite_scenario(tmp_path)
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    update_join_fences = bot._sync_continuity_store.update_join_fences
    invite_fence_started = threading.Event()
    release_invite_fence = threading.Event()

    def block_invite_fence_persistence(
        *,
        add: tuple[str, ...] = (),
        remove: tuple[str, ...] = (),
        retain: tuple[str, ...] | None = None,
    ) -> object:
        if add:
            invite_fence_started.set()
            assert release_invite_fence.wait(timeout=2)
        return update_join_fences(add=add, remove=remove, retain=retain)

    monkeypatch.setattr(bot._sync_continuity_store, "update_join_fences", block_invite_fence_persistence)
    invite_task = asyncio.create_task(_handle_invite(bot, room, event))
    try:
        assert await asyncio.to_thread(invite_fence_started.wait, 2)
        # Owned nio publishes authoritative room membership before notifying consumers.
        bot.client.invited_rooms.pop(room.room_id)

        release_invite_fence.set()
        await invite_task

        join_room.assert_not_awaited()
        client = bot.client
        assert client is not None
        assert room.room_id not in client.invited_rooms
        assert _pending_room_invites(config, _INVITEE) == {}
    finally:
        release_invite_fence.set()


@pytest.mark.asyncio
async def test_reconciliation_forgets_refused_invites_and_survives_a_failing_join(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Refused inviters leave no pending entries, and one failing join does not stop the pass."""
    config, bot, _room, _event = _live_invite_scenario(tmp_path)
    config.agents[_INVITEE].accept_invites = ["@owner:localhost"]
    bot.client.invited_rooms = {}
    failing, refused, joinable = "!a-failing:localhost", "!b-refused:localhost", "!c-joinable:localhost"
    _cache_current_invite(bot, failing, "@owner:localhost")
    _cache_current_invite(bot, refused, "@outsider:localhost")
    _cache_current_invite(bot, joinable, "@owner:localhost")
    await bot._room_lifecycle._record_pending_room_invite(refused, "@outsider:localhost")

    async def join_room(_client: object, room_id: str) -> RoomJoinOutcome:
        return RoomJoinOutcome.RETRYABLE_FAILURE if room_id == failing else RoomJoinOutcome.JOINED

    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", AsyncMock(side_effect=join_room))

    await bot._room_lifecycle.reconcile_pending_invites()

    assert bot._room_lifecycle.invited_room_ids() == {joinable}
    assert _pending_room_invites(config, _INVITEE) == {failing: "@owner:localhost"}


@pytest.mark.asyncio
async def test_withdrawn_invites_leave_no_pending_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invitations withdrawn before their background join cannot accumulate in the durable ledger."""
    config, bot, _room, _event = _live_invite_scenario(tmp_path)
    bot.client.invited_rooms = {}
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    for index in range(20):
        room_id = f"!withdrawn-{index}:localhost"
        current = _cache_current_invite(bot, room_id, "@owner:localhost")
        await bot._room_lifecycle._record_pending_room_invite(room_id, "@owner:localhost")
        bot.client.invited_rooms.pop(room_id)
        await bot._room_lifecycle._handle_recorded_invite(current, "@owner:localhost")

    join_room.assert_not_awaited()
    assert _pending_room_invites(config, _INVITEE) == {}


@pytest.mark.asyncio
async def test_pending_invite_ledger_keeps_only_the_newest_invites_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invitations whose joins keep failing stay retryable only up to the cap, and saves leave the loop thread."""
    config, bot, _room, _event = _live_invite_scenario(tmp_path)
    monkeypatch.setattr("mindroom.bot_room_lifecycle._MAX_PENDING_ROOM_INVITES", 3)
    save_threads: list[threading.Thread] = []
    save = invited_rooms_store._save_pending_room_invites

    def save_from_thread(path: Path, pending_invites: dict[str, str]) -> bool:
        save_threads.append(threading.current_thread())
        return save(path, pending_invites)

    monkeypatch.setattr("mindroom.matrix.invited_rooms_store._save_pending_room_invites", save_from_thread)

    for index in range(5):
        await bot._room_lifecycle._record_pending_room_invite(f"!failing-{index}:localhost", "@owner:localhost")

    assert list(_pending_room_invites(config, _INVITEE)) == [
        "!failing-2:localhost",
        "!failing-3:localhost",
        "!failing-4:localhost",
    ]
    assert len(save_threads) == 5
    assert threading.current_thread() not in save_threads


@pytest.mark.asyncio
async def test_agent_joins_configured_rooms(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test that agents join their configured rooms on startup."""
    # Create a mock agent user
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )

    # Create the agent bot with configured rooms
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room1:localhost", "!room2:localhost"],
    )
    install_runtime_journal_support(bot)

    # Mock the client
    mock_client = AsyncMock()
    bot.client = mock_client

    # Track which rooms were joined
    joined_rooms = []

    async def mock_join_room(_client: AsyncMock, room_id: str) -> RoomJoinOutcome:
        joined_rooms.append(room_id)
        return RoomJoinOutcome.JOINED

    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", mock_join_room)

    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[]))

    # Test that the bot joins its configured rooms
    await bot._room_lifecycle.join_configured_rooms()

    # Verify the bot joined both configured rooms
    assert len(joined_rooms) == 2
    assert "!room1:localhost" in joined_rooms
    assert "!room2:localhost" in joined_rooms


@pytest.mark.asyncio
async def test_agent_skips_rejoining_rooms_it_already_has(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Agents should skip redundant joins for rooms they are already in."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room1:localhost", "!room2:localhost"],
    )
    install_runtime_journal_support(bot)

    mock_client = AsyncMock()
    mock_client.rooms = {"!room1:localhost": MagicMock()}
    bot.client = mock_client

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=["!room1:localhost"]))

    await bot._room_lifecycle.join_configured_rooms()

    join_room.assert_awaited_once_with(mock_client, "!room2:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [True, False])
async def test_only_an_accepted_configured_join_runs_room_setup(
    accepted: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A joined room's reconcile and a new room's join run the room setup only once the membership change succeeds."""
    joined_room, new_room = "!room1:localhost", "!room2:localhost"
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=[joined_room, new_room],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    bot.client.rooms = {joined_room: MagicMock()}
    change_membership = AsyncMock(return_value=accepted)
    on_room_joined = AsyncMock()
    on_configured_room_joined = AsyncMock()
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=change_membership,
        on_room_joined=on_room_joined,
        on_configured_room_joined=on_configured_room_joined,
    )
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[joined_room]))

    await bot._room_lifecycle.join_configured_rooms()

    assert sorted(args for args, _ in change_membership.await_args_list) == [(joined_room, "join"), (new_room, "join")]
    set_up = [joined_room, new_room] if accepted else []
    assert sorted(room_id for (room_id,), _ in on_room_joined.await_args_list) == set_up
    assert sorted(room_id for (room_id,), _ in on_configured_room_joined.await_args_list) == set_up


@pytest.mark.asyncio
async def test_startup_already_joined_reconciles_gateway_without_membership_http(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A journal-current startup room performs setup without fabricating a join."""
    room_id = "!room1:localhost"
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=[room_id],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    bot.client.rooms = {room_id: MagicMock()}
    principal = MagicMock()
    principal.ingestion_membership_position = AsyncMock(
        return_value=RoomMembershipPosition("join", 4),
    )
    session = MagicMock()
    session.wait_for_membership_idle = AsyncMock()
    session.next_batch = AsyncMock(return_value=None)
    session.change_membership = AsyncMock(return_value=True)
    session.wait_for_room_ready = AsyncMock(return_value=True)
    bot.journal_principal = MagicMock(return_value=principal)
    bot._ingestion_session = session
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=_DURABLE_MEMBERSHIP_GATEWAY.__get__(bot, AgentBot),
    )
    bot._post_join_room_setup = AsyncMock()
    monkeypatch.setattr(
        "mindroom.bot_room_lifecycle.get_joined_rooms",
        AsyncMock(return_value=[room_id]),
    )

    await bot._room_lifecycle.join_configured_rooms()

    session.wait_for_membership_idle.assert_awaited_once_with()
    principal.ingestion_membership_position.assert_awaited_once_with(room_id)
    session.change_membership.assert_not_awaited()
    session.wait_for_room_ready.assert_awaited_once_with(room_id)
    bot.client.join.assert_not_awaited()


@pytest.mark.asyncio
async def test_unconfigured_leave_uses_durable_gateway_without_direct_http(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Managed cleanup delegates its one leave fate to the owned nio session."""
    room_id = "!old:localhost"
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=[],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    principal = MagicMock()
    principal.ingestion_membership_position = AsyncMock(
        return_value=RoomMembershipPosition("join", 4),
    )
    session = MagicMock()
    session.wait_for_membership_idle = AsyncMock()
    session.next_batch = AsyncMock(return_value=None)
    session.change_membership = AsyncMock(return_value=True)
    bot.journal_principal = MagicMock(return_value=principal)
    bot._ingestion_session = session
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=_DURABLE_MEMBERSHIP_GATEWAY.__get__(bot, AgentBot),
    )
    monkeypatch.setattr(
        "mindroom.bot_room_lifecycle.get_joined_rooms",
        AsyncMock(return_value=[room_id]),
    )
    monkeypatch.setattr(
        "mindroom.matrix.rooms.is_dm_room",
        AsyncMock(return_value=False),
    )

    await bot._room_lifecycle.leave_unconfigured_rooms()

    session.change_membership.assert_awaited_once_with(
        operation_id=UUID("46fba72c-1729-5252-a01c-ca8a8746cc6e"),
        room_id=room_id,
        previous_membership="join",
        previous_epoch=4,
        current_membership="leave",
    )
    bot.client.room_leave.assert_not_awaited()


@pytest.mark.asyncio
async def test_join_configured_rooms_retries_when_membership_inventory_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unreadable joined-room inventory must not block idempotent join recovery."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room1:localhost", "!room2:localhost"],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=None))
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    await bot._room_lifecycle.join_configured_rooms()

    assert {call.args[1] for call in join_room.await_args_list} == {
        "!room1:localhost",
        "!room2:localhost",
    }
    assert bot._room_lifecycle.decrypt_notice_is_fenced("!room1:localhost")
    assert bot._room_lifecycle.decrypt_notice_is_fenced("!room2:localhost")


@pytest.mark.asyncio
async def test_stale_client_room_after_leave_cannot_reopen_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only authoritative server membership can reopen a locally departed room."""
    room_id = "!room1:localhost"
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=[room_id],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    bot.client.rooms = {room_id: MagicMock()}
    failure = RuntimeError("durable join failed before publication")
    join_room = AsyncMock(side_effect=failure)
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[]))
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    await admit_room_membership(bot.journal_principal(), room_id, "leave")
    with pytest.raises(RuntimeError) as raised:
        await bot._room_lifecycle.join_configured_rooms()

    assert raised.value is failure
    join_room.assert_awaited_once_with(bot.client, room_id)
    assert await membership_position(bot.journal_principal(), room_id) == RoomMembershipPosition("leave", 1)
    assert bot._room_lifecycle.decrypt_notice_is_fenced(room_id)


@pytest.mark.asyncio
async def test_agent_rejoins_persisted_invited_rooms_on_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Persisted ad-hoc invited rooms should be reconciled during startup joins."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    accept_invites=True,
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    invited_path = _invited_rooms_path(config, "agent1")
    invited_path.parent.mkdir(parents=True, exist_ok=True)
    invited_path.write_text('[\n  "!invited-room:localhost"\n]\n', encoding="utf-8")

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)

    mock_client = AsyncMock()
    bot.client = mock_client

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[]))

    await bot._room_lifecycle.join_configured_rooms()

    join_room.assert_awaited_once_with(mock_client, "!invited-room:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "protection", "pruned"),
    [
        pytest.param(HttpError(403, "M_FORBIDDEN"), None, True, id="forbidden"),
        pytest.param(HttpError(404, "M_NOT_FOUND"), None, True, id="not-found"),
        pytest.param(HttpError(403, "M_UNKNOWN"), None, False, id="other-errcode"),
        pytest.param(HttpError(429, "M_LIMIT_EXCEEDED"), None, False, id="rate-limited"),
        pytest.param(HttpError(503, "M_NOT_FOUND"), None, False, id="unavailable"),
        pytest.param(None, None, False, id="no-http-error"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "configured", False, id="configured"),
        pytest.param(HttpError(404, "M_NOT_FOUND"), "retained", False, id="retained"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "unrelated-pending", False, id="other-pending-invite"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "unrelated-invited", False, id="other-client-invite"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "unrelated-disallowed", True, id="other-disallowed-invite"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "pending", False, id="pending-invite"),
        pytest.param(HttpError(403, "M_FORBIDDEN"), "invited", False, id="new-client-invite"),
        pytest.param(HttpError(404, "M_NOT_FOUND"), "joined", False, id="new-client-join"),
    ],
)
async def test_startup_prunes_only_unreachable_invited_rooms(
    tmp_path: Path,
    error: HttpError | None,
    protection: str | None,
    pruned: bool,
) -> None:
    """Only terminal failures for stale invited-only rooms stop retries across restarts."""
    config, bot = _invitee_bot(tmp_path)
    client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    client.rooms = {}
    bot.client = client
    room_id, other_room, sender = "!saved:localhost", "!pending:localhost", "@alice:localhost"
    config.agents[_INVITEE].accept_invites = [sender]
    remember_invited_room(_invited_rooms_path(config, _INVITEE), room_id)
    lifecycle = bot._room_lifecycle
    lifecycle._welcomed_room_ids.add(room_id)
    if protection == "unrelated-pending":
        await lifecycle._record_pending_room_invite(other_room, sender)
    elif protection in {"unrelated-invited", "unrelated-disallowed"}:
        inviter = sender if protection == "unrelated-invited" else "@stranger:localhost"
        client.invited_rooms[other_room] = _current_invite(other_room, inviter)

    async def join(**_kwargs: object) -> bool:
        if protection == "pending":
            await lifecycle._record_pending_room_invite(room_id, sender)
        elif protection == "invited":
            client.invited_rooms[room_id] = _current_invite(room_id, sender)
        elif protection == "joined":
            client.rooms[room_id] = nio.MatrixRoom(room_id, bot.agent_user.user_id)
        if error is not None:
            raise error
        return False

    change_membership = AsyncMock(side_effect=join)
    bot._ingestion_session = MagicMock(
        wait_for_membership_idle=AsyncMock(),
        next_batch=AsyncMock(return_value=None),
        change_membership=change_membership,
    )
    lifecycle.deps = replace(
        lifecycle.deps,
        change_membership=_DURABLE_MEMBERSHIP_GATEWAY.__get__(bot, AgentBot),
        get_configured_rooms=lambda: [room_id] if protection == "configured" else [],
        get_retained_room_ids=lambda: {room_id} if protection == "retained" else set(),
    )

    with capture_logs() as logs:
        await lifecycle.join_configured_rooms()

    assert lifecycle.invited_room_ids() == (set() if pruned else {room_id})
    assert (room_id in lifecycle._welcomed_room_ids) is not pruned
    assert lifecycle.decrypt_notice_is_fenced(room_id) is not pruned
    expected_pending = {other_room: sender} if protection == "unrelated-pending" else {}
    if protection == "pending":
        expected_pending[room_id] = sender
    assert _pending_room_invites(config, _INVITEE) == expected_pending
    assert any(entry["event"] == "Failed to join room" for entry in logs) is not pruned
    if pruned:
        assert error is not None
        assert [
            (entry["log_level"], entry["room_id"], entry["http_status"], entry["errcode"])
            for entry in logs
            if entry["event"] == "Forgot unreachable invited room"
        ] == [("info", room_id, error.status, error.errcode)]
        await lifecycle.join_configured_rooms()
    change_membership.assert_awaited_once()


@pytest.mark.asyncio
async def test_startup_joins_configured_and_retained_before_invited_only_rooms(tmp_path: Path) -> None:
    """A saved restricted room can be joined once its configured prerequisite is joined."""
    config = _invitee_config(tmp_path)
    prerequisite, configured = "!m-required:localhost", "!z-configured:localhost"
    retained = "!r-retained:localhost"
    ad_hoc, restricted = "!a-ad-hoc:localhost", "!b-restricted:localhost"
    invited_path = _invited_rooms_path(config, _INVITEE)
    for room_id in (restricted, ad_hoc):
        remember_invited_room(invited_path, room_id)
    joined_rooms: list[str] = []

    async def join(
        room_id: str,
        target_membership: str,
        *,
        on_http_error: Callable[[HttpError], None] | None = None,
        **_kwargs: object,
    ) -> bool:
        assert target_membership == "join"
        if room_id == restricted and prerequisite not in joined_rooms:
            assert on_http_error is not None
            on_http_error(HttpError(403, "M_FORBIDDEN"))
            return False
        joined_rooms.append(room_id)
        return True

    lifecycle = _invitee_room_lifecycle(config, AsyncMock(side_effect=join))
    lifecycle.deps = replace(
        lifecycle.deps,
        get_configured_rooms=lambda: [configured, prerequisite],
        get_retained_room_ids=lambda: {retained},
    )

    await lifecycle.join_configured_rooms()

    assert joined_rooms == [prerequisite, retained, configured, ad_hoc, restricted]
    assert lifecycle.invited_room_ids() == {ad_hoc, restricted}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prune_blocker",
    [
        "configured-join-failed",
        "configured-reconcile-failed",
        "invited-room-joined",
        "invited-join-failed",
        "unknown-membership",
    ],
)
async def test_startup_keeps_denied_invited_rooms_when_other_memberships_are_unsettled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prune_blocker: str,
) -> None:
    """An invited room may be reachable once its prerequisite membership settles."""
    config = _invitee_config(tmp_path)
    restricted, other = "!a-restricted:localhost", "!b-prerequisite:localhost"
    invited_path = _invited_rooms_path(config, _INVITEE)
    remember_invited_room(invited_path, restricted)
    if prune_blocker in {"invited-room-joined", "invited-join-failed"}:
        remember_invited_room(invited_path, other)

    async def join(
        room_id: str,
        target_membership: str,
        *,
        on_http_error: Callable[[HttpError], None] | None = None,
        **_kwargs: object,
    ) -> bool:
        assert target_membership == "join"
        if room_id == other and prune_blocker == "invited-room-joined":
            return True
        if on_http_error is not None:
            on_http_error(HttpError(403, "M_FORBIDDEN") if room_id == restricted else HttpError(503))
        return False

    change_membership = AsyncMock(side_effect=join)
    lifecycle = _invitee_room_lifecycle(config, change_membership)
    if prune_blocker.startswith("configured-"):
        lifecycle.deps = replace(lifecycle.deps, get_configured_rooms=lambda: [other])
    if prune_blocker == "configured-reconcile-failed":
        monkeypatch.setattr(bot_room_lifecycle, "get_joined_rooms", AsyncMock(return_value=[other]))
    elif prune_blocker == "unknown-membership":
        monkeypatch.setattr(bot_room_lifecycle, "get_joined_rooms", AsyncMock(return_value=None))

    with capture_logs() as logs:
        await lifecycle.join_configured_rooms()

    attempts = [args[0] for args, _ in change_membership.await_args_list]
    expected = {
        "configured-join-failed": [other, restricted],
        "configured-reconcile-failed": [other, restricted],
        "invited-room-joined": [restricted, other],
        "invited-join-failed": [restricted, other],
        "unknown-membership": [restricted],
    }
    assert attempts == expected[prune_blocker]
    assert restricted in lifecycle.invited_room_ids()
    assert lifecycle.decrypt_notice_is_fenced(restricted)
    assert any(
        entry["event"] == "Failed to join room" and entry["room_id"] == restricted and entry["log_level"] == "warning"
        for entry in logs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_write", ["invited-rooms", "join-fences"])
async def test_startup_continues_when_forgetting_an_unreachable_invited_room_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_write: str,
) -> None:
    """A prune write failure preserves the saved room without blocking other cleanup."""
    config = _invitee_config(tmp_path)
    stale, other = "!a-stale:localhost", "!b-stale:localhost"
    invited_path = _invited_rooms_path(config, _INVITEE)
    for room_id in (stale, other):
        remember_invited_room(invited_path, room_id)

    async def join(
        _room_id: str,
        target_membership: str,
        *,
        on_http_error: Callable[[HttpError], None] | None = None,
        **_kwargs: object,
    ) -> bool:
        assert target_membership == "join"
        assert on_http_error is not None
        on_http_error(HttpError(404, "M_NOT_FOUND"))
        return False

    change_membership = AsyncMock(side_effect=join)
    lifecycle = _invitee_room_lifecycle(config, change_membership)
    if failed_write == "invited-rooms":
        save = invited_rooms_store._save_invited_rooms
        monkeypatch.setattr(
            invited_rooms_store,
            "_save_invited_rooms",
            lambda path, rooms: stale in rooms and save(path, rooms),
        )
    else:
        clear = lifecycle._clear_join_decrypt_notice_fence

        async def clear_fence(room_id: str) -> None:
            if room_id == stale:
                msg = "read-only fence store"
                raise OSError(msg)
            await clear(room_id)

        monkeypatch.setattr(lifecycle, "_clear_join_decrypt_notice_fence", clear_fence)

    with capture_logs() as logs:
        await lifecycle.join_configured_rooms()

    assert [args[0] for args, _ in change_membership.await_args_list] == [stale, other]
    assert lifecycle.invited_room_ids() == {stale}
    assert [
        (entry["log_level"], entry["room_id"], entry["exc_info"])
        for entry in logs
        if entry["event"] == "Failed to forget unreachable invited room"
    ] == [("warning", stale, True)]


@pytest.mark.asyncio
async def test_accepted_agent_invite_persists_and_rejoins_on_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An accepted internal agent invite is durable desired membership and restores the room's schedules."""
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(display_name="Agent 1", role="Test agent"),
                _INVITEE: AgentConfig(display_name="Invitee"),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_invitee_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()
    bot.client.rooms = {}

    fenced_during_join: list[bool] = []

    async def join_room_while_sync_is_live(_client: object, room_id: str) -> RoomJoinOutcome:
        fenced_during_join.append(bot._room_lifecycle.decrypt_notice_is_fenced(room_id))
        return RoomJoinOutcome.JOINED

    join_room = AsyncMock(side_effect=join_room_while_sync_is_live)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    welcome_message = AsyncMock()
    monkeypatch.setattr(bot._room_lifecycle, "send_welcome_message_if_empty", welcome_message)
    restore_room = AsyncMock(return_value=0)
    monkeypatch.setattr(bot.orchestrator.scheduled_tasks, "restore_room", restore_room)

    room = MagicMock(room_id="!agent-invited:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@mindroom_agent1:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_awaited_once_with(bot.client, "!agent-invited:localhost")
    restore_room.assert_awaited_once_with(bot, "!agent-invited:localhost")
    assert fenced_during_join == [True]
    welcome_message.assert_not_awaited()
    assert bot._room_lifecycle.decrypt_notice_is_fenced("!agent-invited:localhost")
    assert bot._room_lifecycle.invited_room_ids() == {"!agent-invited:localhost"}
    assert _invited_rooms_path(config, _INVITEE).read_text(encoding="utf-8") == ('[\n  "!agent-invited:localhost"\n]\n')

    restarted_bot = make_test_agent_bot(
        agent_user=_invitee_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(restarted_bot)
    restarted_bot.client = AsyncMock()
    restarted_bot.client.rooms = {}
    join_room.reset_mock()
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[]))
    monkeypatch.setattr(restarted_bot, "_post_join_room_setup", AsyncMock())

    await restarted_bot._room_lifecycle.join_configured_rooms()

    join_room.assert_awaited_once_with(restarted_bot.client, "!agent-invited:localhost")


@pytest.mark.asyncio
async def test_live_invite_forbidden_join_remains_retryable(
    tmp_path: Path,
) -> None:
    """A live invite's ambiguous forbidden join must remain retryable."""
    config, bot = _invitee_bot(tmp_path)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.rooms = {}
    bot.client.join = AsyncMock(return_value=nio.JoinError("forbidden", "M_FORBIDDEN"))

    with pytest.raises(RuntimeError, match="Failed to join invited room"):
        await _handle_invite(
            bot,
            MagicMock(room_id="!failed:localhost", canonical_alias=None),
            MagicMock(sender="@owner:localhost"),
        )
    assert _pending_room_invites(config, _INVITEE) == {
        "!failed:localhost": "@owner:localhost",
    }
    assert bot._room_lifecycle.decrypt_notice_is_fenced("!failed:localhost")


@pytest.mark.asyncio
async def test_unconfirmed_invite_join_failure_retains_retry_state(
    tmp_path: Path,
) -> None:
    """The durable boolean result cannot establish a terminal join rejection."""
    config, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}
    bot.client.join = AsyncMock(return_value=nio.JoinError("bad state", "M_BAD_STATE"))
    event = nio.InviteEvent.parse_event(
        {
            "type": "m.room.member",
            "sender": "@owner:localhost",
            "state_key": bot.agent_user.user_id,
            "content": {"membership": "invite"},
        },
    )
    assert isinstance(event, nio.InviteMemberEvent)

    room = _cache_current_invite(bot, "!invalid-state:localhost", event.sender)
    await bot._room_lifecycle.on_invite(room, event)
    assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)

    bot.client.join.assert_awaited_once_with("!invalid-state:localhost")
    assert await bot._journal_dispatcher.store.pending() == ()
    assert bot._room_lifecycle.decrypt_notice_is_fenced("!invalid-state:localhost")
    assert "!invalid-state:localhost" in _pending_room_invites(config, _INVITEE)


@pytest.mark.asyncio
async def test_recovered_invite_without_current_invite_is_forgotten_without_joining(
    tmp_path: Path,
) -> None:
    """A durable pending record must not supply inviter authority, and is forgotten once its invite is gone."""
    config, bot = _invitee_bot(tmp_path)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.rooms = {}
    bot.client.invited_rooms = {}
    bot.client.join = AsyncMock(return_value=nio.JoinError("not invited", "M_FORBIDDEN"))
    room_id = "!revoked-invite:localhost"
    await bot._room_lifecycle._record_pending_room_invite(room_id, "@owner:localhost")

    await bot._room_lifecycle.reconcile_pending_invites()
    await bot._room_lifecycle.reconcile_pending_invites()

    bot.client.join.assert_not_awaited()
    assert _pending_room_invites(config, _INVITEE) == {}
    assert not bot._room_lifecycle.decrypt_notice_is_fenced(room_id)


@pytest.mark.asyncio
async def test_initial_sync_invite_is_current_membership_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An invite is current membership work during initial sync."""
    _, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    welcome_message = AsyncMock()
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    monkeypatch.setattr(bot._room_lifecycle, "send_welcome_message_if_empty", welcome_message)
    event = nio.InviteEvent.parse_event(
        {
            "type": "m.room.member",
            "sender": "@owner:localhost",
            "state_key": bot.agent_user.user_id,
            "content": {"membership": "invite"},
        },
    )
    assert isinstance(event, nio.InviteMemberEvent)
    room = _cache_current_invite(bot, "!invited:localhost", event.sender)

    await bot._room_lifecycle.on_invite(room, event)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    join_room.assert_awaited_once_with(bot.client, room.room_id)
    welcome_message.assert_not_awaited()
    assert bot._room_lifecycle.invited_room_ids() == {room.room_id}
    assert await bot._journal_dispatcher.store.pending() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "state_key", "membership"),
    [
        ("m.room.name", "", None),
        ("m.room.member", "@other:localhost", "invite"),
        ("m.room.member", "self", "leave"),
    ],
    ids=["room-metadata", "other-member", "non-invite-membership"],
)
async def test_only_authenticated_self_invites_start_invite_work(
    tmp_path: Path,
    event_type: str,
    state_key: str,
    membership: str | None,
) -> None:
    """Unrelated invite-state callbacks must not create join authority or work."""
    config = bind_runtime_paths(
        Config(agents={_INVITEE: AgentConfig(display_name="Invitee")}),
        test_runtime_paths(tmp_path),
    )
    room = _current_invite("!metadata:localhost", "@event-sender:localhost")
    change_membership = AsyncMock(return_value=True)
    lifecycle = _invitee_room_lifecycle(config, change_membership, current_invite=room)
    event = nio.InviteEvent.parse_event(
        {
            "type": event_type,
            "sender": "@event-sender:localhost",
            "state_key": _invitee_user().user_id if state_key == "self" else state_key,
            "content": {"membership": membership} if membership is not None else {"name": "Project"},
        },
    )
    assert isinstance(event, nio.InviteEvent)

    await lifecycle.on_invite(room, event)
    assert await wait_for_background_tasks(timeout=1, owner=lifecycle.deps.runtime)

    assert _pending_room_invites(config, _INVITEE) == {}
    change_membership.assert_not_awaited()


@pytest.mark.asyncio
async def test_invite_sync_callback_runs_durable_join_in_background(tmp_path: Path) -> None:
    """Durable invite admission must not hold the sync loop across network work."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)
    bot.client = make_matrix_client_mock(user_id=bot.matrix_id.full_id)
    bot.client.rooms = {}
    join_started = asyncio.Event()
    release_join = asyncio.Event()

    async def delayed_invite(_room: nio.MatrixRoom, _sender: str) -> None:
        join_started.set()
        await release_join.wait()

    bot._room_lifecycle._handle_recorded_invite = delayed_invite
    room = nio.MatrixRoom("!background-invite:localhost", bot.matrix_id.full_id)
    event = nio.InviteEvent.parse_event(
        {
            "type": "m.room.member",
            "sender": "@owner:localhost",
            "state_key": bot.matrix_id.full_id,
            "content": {"membership": "invite"},
        },
    )
    assert isinstance(event, nio.InviteEvent)

    callback_task = asyncio.create_task(
        bot._room_lifecycle.on_invite(room, event),
    )
    try:
        await asyncio.wait_for(join_started.wait(), timeout=1)
        await asyncio.sleep(0)
        assert callback_task.done()
        assert bot._room_lifecycle._pending_room_invites == {room.room_id: event.sender}
        # The bot's runtime view owns the handling, so stopping the bot drains it.
        assert len(background_tasks._tasks_for_owner(bot._runtime_view)) == 1
        # The dedicated pending-invite store owns recovery, so no journal row is needed.
        assert await bot._journal_dispatcher.store.pending() == ()
    finally:
        release_join.set()
        await callback_task

    assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
    assert await bot._journal_dispatcher.store.pending() == ()


@pytest.mark.asyncio
async def test_invite_sync_callback_does_not_start_work_when_identity_save_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invite work must not outlive a failed durable identity write."""
    config = bind_runtime_paths(
        Config(agents={_INVITEE: AgentConfig(display_name="Invitee")}),
        test_runtime_paths(tmp_path),
    )
    room = _current_invite("!failed-pending-save:localhost", "@owner:localhost")
    change_membership = AsyncMock(return_value=True)
    lifecycle = _invitee_room_lifecycle(config, change_membership, current_invite=room)
    monkeypatch.setattr("mindroom.matrix.invited_rooms_store._save_pending_room_invites", lambda *_args: False)
    event = nio.InviteEvent.parse_event(
        {
            "type": "m.room.member",
            "sender": "@owner:localhost",
            "state_key": _invitee_user().user_id,
            "content": {"membership": "invite"},
        },
    )
    assert isinstance(event, nio.InviteEvent)

    with pytest.raises(OSError, match="Failed to persist pending room invite"):
        await lifecycle.on_invite(room, event)
    assert await wait_for_background_tasks(timeout=1, owner=lifecycle.deps.runtime)

    change_membership.assert_not_awaited()


@pytest.mark.asyncio
async def test_invite_persistence_failure_propagates_to_sync_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failed invited-room saves must leave invite work retryable."""
    _, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}
    monkeypatch.setattr(
        "mindroom.matrix.client_room_admin.join_room",
        AsyncMock(return_value=RoomJoinOutcome.JOINED),
    )
    monkeypatch.setattr("mindroom.matrix.invited_rooms_store._save_invited_rooms", lambda *_args: False)
    monkeypatch.setattr(bot._room_lifecycle, "send_welcome_message_if_empty", AsyncMock())

    with pytest.raises(OSError, match="Failed to retain invited room"):
        await _handle_invite(
            bot,
            MagicMock(room_id="!failed-save:localhost", canonical_alias=None),
            MagicMock(sender="@owner:localhost"),
        )


@pytest.mark.asyncio
async def test_invite_preserves_room_created_after_lifecycle_loaded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A later invite must not overwrite a hook-created room missing from the lifecycle cache."""
    config, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}

    creator_client = AsyncMock(spec=nio.AsyncClient)
    creator_client.homeserver = "http://localhost:8008"
    creator_client.user_id = bot.agent_user.user_id
    with monkeypatch.context() as patch_context:
        create_room = AsyncMock(return_value="!hook-created:localhost")
        patch_context.setattr("mindroom.hooks.matrix_admin.create_room", create_room)
        admin = build_hook_matrix_admin(
            creator_client,
            runtime_paths_for(config),
            config=config,
        )
        await admin.create_room(name="Hook-created room")

    assert bot._room_lifecycle.invited_room_ids() == {"!hook-created:localhost"}

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    monkeypatch.setattr(bot._room_lifecycle, "send_welcome_message_if_empty", AsyncMock())
    room = MagicMock(room_id="!later-invite:localhost", canonical_alias=None)
    event = MagicMock(sender="@owner:localhost")

    await _handle_invite(bot, room, event)

    expected_rooms = {"!hook-created:localhost", "!later-invite:localhost"}
    assert bot._room_lifecycle.invited_room_ids() == expected_rooms
    assert _invited_rooms_path(config, _INVITEE).read_text(encoding="utf-8") == (
        '[\n  "!hook-created:localhost",\n  "!later-invite:localhost"\n]\n'
    )


@pytest.mark.asyncio
async def test_invite_retries_after_transient_persistence_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed save must not let the next invite erase the first room from memory."""
    config, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}

    attempts = 0
    save = invited_rooms_store._save_invited_rooms

    def fail_first_save(path: Path, room_ids: set[str]) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return False
        return save(path, room_ids)

    monkeypatch.setattr("mindroom.matrix.invited_rooms_store._save_invited_rooms", fail_first_save)
    monkeypatch.setattr(
        "mindroom.matrix.client_room_admin.join_room",
        AsyncMock(return_value=RoomJoinOutcome.JOINED),
    )
    monkeypatch.setattr(bot._room_lifecycle, "send_welcome_message_if_empty", AsyncMock())

    first_room = MagicMock(room_id="!first:localhost", canonical_alias=None)
    event = MagicMock(sender="@owner:localhost")
    with pytest.raises(OSError, match="Failed to retain invited room"):
        await _handle_invite(bot, first_room, event)

    await _handle_invite(bot, first_room, event)
    await _handle_invite(
        bot,
        MagicMock(room_id="!second:localhost", canonical_alias=None),
        event,
    )

    expected_rooms = {"!first:localhost", "!second:localhost"}
    assert bot._room_lifecycle.invited_room_ids() == expected_rooms
    assert _invited_rooms_path(config, _INVITEE).read_text(encoding="utf-8") == (
        '[\n  "!first:localhost",\n  "!second:localhost"\n]\n'
    )


@pytest.mark.asyncio
async def test_concurrent_invite_callbacks_join_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Duplicate invite callbacks for one room should join only once."""
    _, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}

    join_started = asyncio.Event()
    release_join = asyncio.Event()

    async def delayed_join_room(_client: AsyncMock, _room_id: str) -> RoomJoinOutcome:
        join_started.set()
        await release_join.wait()
        return RoomJoinOutcome.JOINED

    join_room = AsyncMock(side_effect=delayed_join_room)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(
            room_id="!agent-invited:localhost",
            chunk=[],
            start="",
            end=None,
        ),
    )
    send_response = AsyncMock(return_value="$welcome")
    install_send_response_mock(bot, send_response)

    room = MagicMock(room_id="!agent-invited:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@owner:localhost")

    first_invite = asyncio.create_task(_handle_invite(bot, room, event))
    await join_started.wait()
    second_invite = asyncio.create_task(_handle_invite(bot, room, event))
    release_join.set()

    await asyncio.gather(first_invite, second_invite)

    join_room.assert_awaited_once_with(bot.client, "!agent-invited:localhost")
    # An invitation gets no welcome: the owner account welcomes only the rooms the config names.
    send_response.assert_not_awaited()
    assert bot._room_lifecycle.invited_room_ids() == {"!agent-invited:localhost"}


@pytest.mark.asyncio
async def test_departure_allows_fresh_reinvite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A new invitation after Nio removes a departed room can join again."""
    _, bot = _invitee_bot(tmp_path)
    bot.client = AsyncMock()
    bot.client.rooms = {}
    room_id = "!reinvited:localhost"
    room = MagicMock(room_id=room_id, canonical_alias=None)
    event = MagicMock(sender="@owner:localhost")
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(
            room_id=room_id,
            chunk=[],
            start="",
            end=None,
        ),
    )
    send_response = AsyncMock(return_value="$welcome")
    install_send_response_mock(bot, send_response)

    await _handle_invite(bot, room, event)
    bot.client.rooms.pop(room_id)
    await bot._room_lifecycle.forget_invited_room(room_id)
    await admit_room_membership(bot.journal_principal(), room_id, "leave")
    await _handle_invite(bot, room, event)

    assert join_room.await_count == 2
    send_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_forgets_persisted_invited_room_after_being_kicked(
    tmp_path: Path,
) -> None:
    """An ephemeral call room cannot be rejoined after its creator removes the agent."""
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    accept_invites=True,
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    room_id = "!agent-call:localhost"
    remember_invited_room(_invited_rooms_path(config, "agent1"), room_id)
    await bot._room_lifecycle.forget_invited_room(room_id)

    assert bot._room_lifecycle.invited_room_ids() == set()
    assert _invited_rooms_path(config, "agent1").read_text(encoding="utf-8") == "[]\n"


@pytest.mark.asyncio
async def test_agent_retries_failed_persisted_invited_room_forget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed departure save must reject work until the durable room is removed."""
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    accept_invites=True,
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    room_id = "!agent-call:localhost"
    remember_invited_room(_invited_rooms_path(config, "agent1"), room_id)
    monkeypatch.setattr("mindroom.matrix.invited_rooms_store._save_invited_rooms", lambda *_args: False)

    with pytest.raises(OSError, match="Failed to forget invited room"):
        await bot._room_lifecycle.forget_invited_room(room_id)

    restarted = make_test_agent_bot(
        agent_user=bot.agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    assert restarted._room_lifecycle.invited_room_ids() == {room_id}

    monkeypatch.undo()
    await bot._room_lifecycle.forget_invited_room(room_id)
    restarted = make_test_agent_bot(
        agent_user=bot.agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    assert restarted._room_lifecycle.invited_room_ids() == set()


@pytest.mark.asyncio
async def test_an_entity_that_stops_accepting_invites_keeps_no_invited_rooms(tmp_path: Path) -> None:
    """A record left from when the entity accepted invites no longer keeps or owns those rooms."""
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    accept_invites=False,
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    room_id = "!old-invite:localhost"
    remember_invited_room(_invited_rooms_path(config, "agent1"), room_id)

    assert bot._room_lifecycle.invited_room_ids() == set()
    assert room_id not in bot.approval_room_ids


_WELCOME_ROOM = "!empty:localhost"


def _welcome_history_event(event_type: str, content: dict[str, object], **fields: object) -> nio.Event:
    event = nio.Event.parse_event(
        {
            "event_id": f"${event_type}",
            "sender": "@alice:localhost",
            "origin_server_ts": 0,
            "type": event_type,
            "content": content,
            **fields,
        },
    )
    assert isinstance(event, nio.Event)
    return event


def _welcome_reaction(target: str) -> nio.Event:
    return _welcome_history_event(
        "m.reaction",
        {"m.relates_to": {"rel_type": "m.annotation", "event_id": target, "key": "👍"}},
        origin_server_ts=1,
    )


@pytest.fixture
def router_welcome(tmp_path: Path) -> tuple[BotRoomLifecycle, AsyncMock, AsyncMock]:
    """A configured room with observable history reads and welcome delivery."""
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=[_WELCOME_ROOM],
    )
    client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client = client
    client.room_messages.return_value = nio.RoomMessagesResponse(_WELCOME_ROOM, [], start="", end=None)
    send_response = AsyncMock(return_value="$welcome")
    install_send_response_mock(bot, send_response)
    return bot._room_lifecycle, client.room_messages, send_response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_only", "end"),
    [(False, None), (True, None), (True, "")],
    ids=["empty", "state-only-missing-end", "state-only-empty-end"],
)
async def test_router_welcome_send_is_idempotent_for_concurrent_empty_room_checks(
    router_welcome: tuple[BotRoomLifecycle, AsyncMock, AsyncMock],
    state_only: bool,
    end: str | None,
) -> None:
    """Room setup is not message history and concurrent checks only send once."""
    lifecycle, room_messages, send_response = router_welcome
    if state_only:
        chunk = [
            _welcome_history_event(
                "m.room.encryption",
                {"algorithm": "m.megolm.v1.aes-sha2"},
                state_key="",
                origin_server_ts=2,
            ),
            member_event("@alice:localhost", "join"),
            _welcome_history_event("m.room.create", {"creator": "@alice:localhost"}, state_key=""),
        ]
        room_messages.return_value = nio.RoomMessagesResponse(_WELCOME_ROOM, chunk, start="", end=end)

    results = await asyncio.gather(*(lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) for _ in range(3)))

    assert results == [True, True, True]
    room_messages.assert_awaited_once()
    send_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_router_welcome_is_suppressed_after_restart_when_reaction_is_newer(
    router_welcome: tuple[BotRoomLifecycle, AsyncMock, AsyncMock],
) -> None:
    """Dendrite can hide the previous welcome if it limits history before filtering by type."""
    lifecycle, room_messages, send_response = router_welcome
    existing_welcome = _welcome_history_event(
        "m.room.message",
        {"msgtype": "m.text", "body": "Welcome to MindRoom"},
        sender=_router_user().user_id,
    )
    timeline = [_welcome_reaction(existing_welcome.event_id), existing_welcome]

    def fetch_page(
        room_id: str,
        *,
        start: str | None = None,
        limit: int = 10,
        message_filter: dict[str, list[str]] | None = None,
        **_kwargs: object,
    ) -> nio.RoomMessagesResponse:
        offset = int(start or "0")
        stop = offset + limit
        chunk = timeline[offset:stop]
        if message_filter is not None and (types := message_filter.get("types")) is not None:
            chunk = [event for event in chunk if event.source["type"] in types]
        # An empty filtered Dendrite page omits the continuation even if older events exist.
        return nio.RoomMessagesResponse(room_id, chunk, start=start or "0", end=str(stop) if chunk else None)

    room_messages.side_effect = fetch_page

    assert await lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) is True
    send_response.assert_not_awaited()
    room_messages.assert_awaited_once()
    request = room_messages.await_args
    assert request.kwargs.get("message_filter") is None
    assert request.kwargs.get("direction", nio.MessageDirection.back) == nio.MessageDirection.back


@pytest.mark.asyncio
@pytest.mark.parametrize("history", ["undecryptable", "decrypted", "redacted", "redacted-encrypted", "older-page"])
async def test_router_welcome_is_suppressed_and_cached_when_room_has_history(
    router_welcome: tuple[BotRoomLifecycle, AsyncMock, AsyncMock],
    history: str,
) -> None:
    """Encrypted and redacted messages count, even behind a page of non-message events."""
    lifecycle, room_messages, send_response = router_welcome
    if history == "decrypted":
        event = _welcome_history_event("m.room.message", {"msgtype": "m.text", "body": "Existing conversation"})
        assert isinstance(event, nio.RoomMessageText)
        event.decrypted = True
    elif history in {"redacted", "redacted-encrypted"}:
        event_type = "m.room.encrypted" if history == "redacted-encrypted" else "m.room.message"
        event = _welcome_history_event(
            event_type,
            {},
            unsigned={"redacted_because": {"sender": "@alice:localhost", "content": {}}},
        )
        assert isinstance(event, nio.RedactedEvent)
    else:
        event = _welcome_history_event(
            "m.room.encrypted",
            {
                "algorithm": "m.megolm.v1.aes-sha2",
                "ciphertext": "opaque",
                "device_id": "DEVICE",
                "sender_key": "sender-key",
                "session_id": "session",
            },
        )
        assert isinstance(event, nio.MegolmEvent)

    if history == "older-page":
        reaction = _welcome_reaction(event.event_id)
        redaction = _welcome_history_event("m.room.redaction", {}, redacts="$deleted", origin_server_ts=2)
        room_messages.side_effect = [
            nio.RoomMessagesResponse(_WELCOME_ROOM, [redaction, reaction], start="", end="t1"),
            nio.RoomMessagesResponse(_WELCOME_ROOM, [event], start="t1", end="t2"),
        ]
    else:
        room_messages.return_value = nio.RoomMessagesResponse(_WELCOME_ROOM, [event], start="", end="t1")

    assert await lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) is True
    assert await lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) is True
    send_response.assert_not_awaited()
    assert [request.kwargs.get("start") for request in room_messages.await_args_list] == (
        [None, "t1"] if history == "older-page" else [None]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ends",
    [tuple(f"t{i}" for i in range(1, 11)), ("t1", "t1"), ("t1", "t2", "t1")],
    ids=["page-limit", "stalled-cursor", "cursor-cycle"],
)
async def test_router_welcome_fails_closed_when_history_remains_unknown(
    router_welcome: tuple[BotRoomLifecycle, AsyncMock, AsyncMock],
    ends: tuple[str, ...],
) -> None:
    """A scan that hits the page limit or a repeated cursor must be retried, not welcomed."""
    lifecycle, room_messages, send_response = router_welcome
    starts = [None, *ends[:-1]]
    pages = [
        nio.RoomMessagesResponse(_WELCOME_ROOM, [], start=start or "", end=end)
        for start, end in zip(starts, ends, strict=True)
    ]
    room_messages.side_effect = [*pages, room_messages.return_value]

    assert await lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) is False
    send_response.assert_not_awaited()

    # When history is available, the next check starts from the beginning and can welcome.
    assert await lifecycle.send_welcome_message_if_empty(_WELCOME_ROOM) is True
    send_response.assert_awaited_once()
    assert [request.kwargs.get("start") for request in room_messages.await_args_list] == [*starts, None]


@pytest.mark.asyncio
async def test_router_welcome_gets_thread_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The welcome is titled without counting toward automatic summaries."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!empty:localhost"],
    )
    bot.client = AsyncMock()
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(room_id="!empty:localhost", chunk=[], start="", end=None),
    )
    install_send_response_mock(bot, AsyncMock(return_value="$welcome"))
    send_message_result = AsyncMock(return_value=None)
    monkeypatch.setattr(notices, "send_message_result", send_message_result)

    assert await bot._room_lifecycle.send_welcome_message_if_empty("!empty:localhost")

    content = send_message_result.await_args.args[2]
    assert content["m.relates_to"]["event_id"] == "$welcome"
    assert content["io.mindroom.thread_summary"]["summary"] == "Welcome to MindRoom"
    assert content["io.mindroom.thread_summary"]["message_count"] == 0
    assert content["io.mindroom.thread_summary"]["model"] == "manual"


@pytest.mark.asyncio
async def test_router_welcome_send_retries_after_delivery_failure(
    tmp_path: Path,
) -> None:
    """A failed welcome delivery should not suppress a later retry."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!empty:localhost"],
    )
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(
            room_id="!empty:localhost",
            chunk=[],
            start="",
            end=None,
        ),
    )
    send_response = AsyncMock(side_effect=[None, "$welcome"])
    install_send_response_mock(bot, send_response)

    assert not await bot._room_lifecycle.send_welcome_message_if_empty("!empty:localhost")
    await bot._room_lifecycle.send_welcome_message_if_empty("!empty:localhost")

    assert bot.client.room_messages.await_count == 2
    assert send_response.await_count == 2


@pytest.mark.asyncio
async def test_router_welcome_lookup_failure_propagates_for_retry(tmp_path: Path) -> None:
    """A failed history lookup must not complete invite delivery."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!empty:localhost"],
    )
    bot.client = AsyncMock()
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesError.from_dict(
            {
                "errcode": "M_UNKNOWN",
                "error": "history unavailable",
            },
            "!empty:localhost",
        ),
    )

    assert not await bot._room_lifecycle.send_welcome_message_if_empty("!empty:localhost")


@dataclass
class _WelcomedRoom:
    bot: AgentBot
    room: nio.MatrixRoom
    members: list[nio.RoomMember]
    edit: AsyncMock

    async def change(self, name: str, membership: str) -> None:
        """Sync adds or drops the agent before the router sees its member event, which returns before the edit."""
        user_id = f"@mindroom_{name}:localhost"
        if membership == "join":
            self.members.append(nio.RoomMember(user_id, name.title(), None))
            self.room.add_member(user_id, name.title(), None)
        else:
            self.members[:] = [member for member in self.members if member.user_id != user_id]
            self.room.remove_member(user_id)
        # The config assigns the agent to the room before it joins, and drops it before it leaves.
        self.bot.config.agents[name].rooms = [self.room.room_id] if membership == "join" else []
        previous = "invite" if membership == "join" else "join"
        await self.bot.steward_duties.member_event(self.room, member_event(user_id, membership, previous))


async def _router_welcomed_an_empty_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _WelcomedRoom:
    """The owner account in a configured room before any agent is assigned to it, which it welcomes with no agents listed."""
    config = bind_runtime_paths(
        Config(
            agents={
                name: AgentConfig(
                    display_name=name.title(),
                    role=f"{name.title()} role",
                    access=ResponderAccessConfig(current_room_members=True),
                )
                for name in ("code", "docs")
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!adhoc:localhost"],
    )
    room = nio.MatrixRoom(room_id="!adhoc:localhost", own_user_id="@mindroom_router:localhost")
    room.members_synced = False
    members: list[nio.RoomMember] = []
    state: dict[tuple[str, str], dict[str, object]] = {}

    async def get_state_event(
        room_id: str,
        event_type: str,
        state_key: str = "",
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        if event_type == "m.room.member" and any(member.user_id == state_key for member in members):
            return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, state_key, room_id)
        content = state.get((event_type, state_key))
        if content is None:
            return nio.RoomGetStateEventError("Absent", "M_NOT_FOUND", room_id=room_id)
        return nio.RoomGetStateEventResponse(content, event_type, state_key, room_id)

    async def put_state(
        room_id: str,
        event_type: str,
        content: dict[str, object],
        state_key: str = "",
    ) -> nio.RoomPutStateResponse:
        state[event_type, state_key] = content
        return nio.RoomPutStateResponse("$state", room_id)

    bot.client = make_matrix_client_mock(user_id=room.own_user_id)
    bot.client.rooms = {room.room_id: room}
    bot.client.joined_members = AsyncMock(
        side_effect=lambda room_id: nio.JoinedMembersResponse(members=list(members), room_id=room_id),
    )
    # Membership events also reconcile room state; model a healthy homeserver for that work.
    bot.client.room_get_state_event = AsyncMock(side_effect=get_state_event)
    bot.client.room_put_state = AsyncMock(side_effect=put_state)
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(room_id="!adhoc:localhost", chunk=[], start="", end=None),
    )
    install_send_response_mock(bot, AsyncMock(return_value="$welcome"))
    edit = AsyncMock(return_value=MagicMock(spec=DeliveredMatrixEvent))
    monkeypatch.setattr(bot_room_lifecycle, "edit_message_outcome", edit)
    await bot._room_lifecycle.send_welcome_message_if_empty("!adhoc:localhost")
    return _WelcomedRoom(bot, room, members, edit)


@pytest.mark.asyncio
async def test_router_welcome_lists_agents_that_join_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A router invited before the agents edits its welcome to list the agents in the room as they join and leave."""
    welcomed = await _router_welcomed_an_empty_room(tmp_path, monkeypatch)
    lifecycle = welcomed.bot._room_lifecycle
    real_fence = lifecycle.deps.admit_response
    fenced = False

    @asynccontextmanager
    async def fence() -> AsyncIterator[None]:
        nonlocal fenced
        async with real_fence():
            fenced = True
            try:
                yield
            finally:
                fenced = False

    edits_fenced: list[bool] = []
    welcomed.edit.side_effect = lambda *_args, **_kwargs: edits_fenced.append(fenced) or welcomed.edit.return_value
    lifecycle.deps = replace(lifecycle.deps, admit_response=fence)

    for name, membership in [("code", "join"), ("docs", "join"), ("docs", "join"), ("docs", "leave")]:
        await welcomed.change(name, membership)
        assert await wait_for_background_tasks(timeout=1, owner=welcomed.bot._runtime_view)

    calls = welcomed.edit.await_args_list
    texts = [await_call.args[4] for await_call in calls]
    # The repeated join of an agent already listed leaves the welcome as it is.
    assert [await_call.args[2] for await_call in calls] == ["$welcome"] * 3
    code = "\u2022 **Code** (alias `code`): Code role"
    docs = "\u2022 **Docs** (alias `docs`): Docs role"
    assert [(code in text, docs in text) for text in texts] == [(True, False), (True, True), (True, False)]
    # The edit keeps the welcome from waking the agents it lists, and runs where an access reload cannot pass it.
    assert all(await_call.args[3]["com.mindroom.skip_mentions"] is True for await_call in calls)
    assert edits_fenced == [True, True, True]


@pytest.mark.asyncio
async def test_welcome_is_not_edited_in_a_room_the_config_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A room the config no longer names keeps the welcome it has, though the owner account is still joined to it."""
    welcomed = await _router_welcomed_an_empty_room(tmp_path, monkeypatch)
    welcomed.bot.rooms = []
    await welcomed.change("code", "join")
    assert await wait_for_background_tasks(timeout=1, owner=welcomed.bot._runtime_view)
    welcomed.edit.assert_not_awaited()


@pytest.mark.asyncio
async def test_router_membership_handling_does_not_wait_for_the_welcome_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edit stuck on a slow homeserver holds no later event of the room."""
    welcomed = await _router_welcomed_an_empty_room(tmp_path, monkeypatch)
    answered = asyncio.Event()

    async def slow_edit(*_args: object) -> object:
        await answered.wait()
        return welcomed.edit.return_value

    welcomed.edit.side_effect = slow_edit
    await asyncio.wait_for(welcomed.change("code", "join"), timeout=1)
    answered.set()
    assert await wait_for_background_tasks(timeout=1, owner=welcomed.bot._runtime_view)
    welcomed.edit.assert_awaited_once()


@pytest.mark.asyncio
async def test_router_startup_welcome_without_requester_omits_responder_list(tmp_path: Path) -> None:
    """Startup welcomes should not use internal bot permissions to advertise responders."""
    config = bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    role="Writes code",
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!startup:localhost"],
    )
    room = nio.MatrixRoom(room_id="!startup:localhost", own_user_id="@mindroom_router:localhost")
    room.add_member("@mindroom_code:localhost", "Code", None)
    room.members_synced = True
    bot.client = AsyncMock()
    bot.client.rooms = {"!startup:localhost": room}
    bot.client.room_messages = AsyncMock(
        return_value=nio.RoomMessagesResponse(
            room_id="!startup:localhost",
            chunk=[],
            start="",
            end=None,
        ),
    )
    send_response = AsyncMock(return_value="$welcome")
    install_send_response_mock(bot, send_response)

    await bot._room_lifecycle.send_welcome_message_if_empty("!startup:localhost")

    response_text = send_response.await_args.kwargs["response_text"]
    assert "\U0001f9e0 **Available agents and teams in this room:**" not in response_text
    assert "@mindroom_code" not in response_text


@pytest.mark.asyncio
@pytest.mark.parametrize("router", [{}, {"accept_invites": True}], ids=["unset", "legacy-true"])
async def test_owner_declines_invites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    router: dict[str, object],
) -> None:
    """The owner account joins no room it is invited to, whatever an old `router.accept_invites` says."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default", **router)),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    room = MagicMock(room_id="!agent-invited:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@owner:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_not_awaited()
    assert bot._room_lifecycle.invited_room_ids() == set()
    assert not _invited_rooms_path(config, ROUTER_AGENT_NAME).exists()


@pytest.mark.asyncio
async def test_owner_stays_in_a_joined_room_nothing_tracks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The owner account stays in every room it already joined: cleanup makes it leave none."""
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    bot = make_test_agent_bot(
        agent_user=_router_user(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!configured-room:localhost"],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock(rooms={})
    leave = AsyncMock(return_value=[])
    monkeypatch.setattr("mindroom.bot_room_lifecycle.leave_non_dm_rooms", leave)
    monkeypatch.setattr(
        "mindroom.bot_room_lifecycle.get_joined_rooms",
        AsyncMock(return_value=["!configured-room:localhost", "!old-room:localhost"]),
    )

    await bot._room_lifecycle.leave_unconfigured_rooms()

    assert leave.await_args.args[1] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("joined", [[], ["!saved-invite:localhost"]], ids=["invited", "joined"])
async def test_owner_does_not_join_a_room_its_saved_invite_record_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    joined: list[str],
) -> None:
    """A room the router once saved as invited is restored when joined, without a membership command either way."""
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))
    invited_path = _invited_rooms_path(config, ROUTER_AGENT_NAME)
    invited_path.parent.mkdir(parents=True, exist_ok=True)
    invited_path.write_text('[\n  "!saved-invite:localhost"\n]\n', encoding="utf-8")
    bot = make_test_agent_bot(agent_user=_router_user(), config=config, runtime_paths=runtime_paths_for(config))
    install_runtime_journal_support(bot)
    bot.client = AsyncMock(invited_rooms={"!saved-invite:localhost": MagicMock()})
    snooze = {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": '["$root","snoozed"]',
        "sender": "@bas:localhost",
        "event_id": "$tag",
        "origin_server_ts": 1,
        "content": {
            "set_by": "@bas:localhost",
            "set_at": "2026-11-13T08:00:00+00:00",
            "data": {"until": "2099-01-01T08:00:00+00:00"},
        },
    }
    bot.client.rooms = {room_id: nio.MatrixRoom(room_id, bot.agent_user.user_id) for room_id in joined}
    bot.client.room_get_state = AsyncMock(return_value=nio.RoomGetStateResponse([snooze], "!saved-invite:localhost"))
    snoozes = ThreadSnoozeRuntimeCoordinator(
        runtime_paths=runtime_paths_for(config),
        config_provider=lambda: config,
        bots=lambda: {ROUTER_AGENT_NAME: bot},
    )
    lifecycle = bot._room_lifecycle
    lifecycle.deps = replace(
        lifecycle.deps,
        change_membership=AsyncMock(return_value=True),
        on_room_joined=lambda room_id: snoozes.restore_room(bot, room_id),
    )
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=joined))

    await lifecycle.join_configured_rooms()

    lifecycle.deps.change_membership.assert_not_awaited()
    assert lifecycle.invited_room_ids() == {"!saved-invite:localhost"}
    # A cold start reads the joined room's state once, so a snooze older than the synced timeline still wakes.
    assert list(snoozes._runtime._snoozes) == [(room_id, "$root") for room_id in joined]
    # The joined room advertises this start's server, as a membership command would have published it.
    published = [
        call.args[0] for call in bot.client.room_put_state.await_args_list if call.args[1] == MINDROOM_SERVER_EVENT_TYPE
    ]
    assert published == joined


@pytest.mark.asyncio
async def test_orphan_cleanup_preserves_router_persisted_invited_room(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Orphan cleanup should not kick the router from an accepted invited room."""
    client = AsyncMock()
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    invited_rooms_path = _invited_rooms_path(config, ROUTER_AGENT_NAME)
    invited_rooms_path.parent.mkdir(parents=True, exist_ok=True)
    invited_rooms_path.write_text('[\n  "!agent-invited:localhost"\n]\n', encoding="utf-8")

    monkeypatch.setattr(
        "mindroom.matrix.room_cleanup.get_joined_rooms",
        AsyncMock(return_value=["!agent-invited:localhost"]),
    )
    monkeypatch.setattr(
        "mindroom.matrix.room_cleanup.get_room_members",
        AsyncMock(return_value=["@mindroom_router:localhost"]),
    )
    monkeypatch.setattr(
        "mindroom.matrix.room_cleanup.persisted_bot_user_ids",
        lambda _runtime_paths: frozenset({"@mindroom_router:localhost"}),
    )
    monkeypatch.setattr("mindroom.matrix.room_cleanup.is_dm_room", AsyncMock(return_value=False))
    client.room_kick = AsyncMock(return_value=nio.RoomKickResponse())

    result = await cleanup_all_orphaned_bots(client, config, runtime_paths_for(config))

    assert result == {}
    client.room_kick.assert_not_called()


@pytest.mark.asyncio
async def test_agent_leaves_unconfigured_rooms(tmp_path: Path) -> None:
    """Test that agents leave rooms they're no longer configured for."""
    # Create a mock agent user
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )

    # Create the agent bot with only room1 configured
    config = bind_runtime_paths(Config(router=RouterConfig(model="default")), test_runtime_paths(tmp_path))

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room1:localhost"],  # Only configured for room1
    )

    # Mock the client
    mock_client = AsyncMock(rooms={})
    mock_client.list_direct_rooms.return_value = nio.DirectRoomsErrorResponse("No direct rooms", "M_NOT_FOUND")
    mock_client.room_get_state.return_value = nio.RoomGetStateResponse([], "!room2:localhost")
    bot.client = mock_client

    # Mock joined_rooms to return both room1 and room2 (agent is in both)
    mock_client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=["!room1:localhost", "!room2:localhost"])

    # Track which rooms were left
    left_rooms = []

    async def mock_room_leave(room_id: str) -> nio.RoomLeaveResponse:
        left_rooms.append(room_id)
        return nio.RoomLeaveResponse()

    mock_client.room_leave = mock_room_leave
    install_runtime_journal_support(bot)

    # Test that the bot leaves unconfigured rooms
    await bot._room_lifecycle.leave_unconfigured_rooms()

    # Verify the bot left room2 (unconfigured) but not room1 (configured)
    assert len(left_rooms) == 1
    assert "!room2:localhost" in left_rooms


@pytest.mark.asyncio
async def test_agent_refuses_invite_when_accept_invites_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Opted-out agents should reject room invites before joining."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    accept_invites=False,
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    room = MagicMock(room_id="!invited-room:localhost")
    event = MagicMock(sender="@user:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_not_awaited()
    assert not _invited_rooms_path(config, "agent1").exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("private", [False, True], ids=["shared", "requester-private"])
async def test_agent_accepts_invite_independently_of_conversation_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    private: bool,
) -> None:
    """Joining must not grant or require permission to converse with an agent."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    private=AgentPrivateConfig(per="user") if private else None,
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    room = MagicMock(room_id="!invited-room:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@intruder:localhost")
    assert not is_sender_allowed_for_responder(
        event.sender,
        "agent1",
        room.room_id,
        config,
        runtime_paths_for(config),
        bot._runtime_view.agent_reply_memberships,
    )

    await _handle_invite(bot, room, event)

    join_room.assert_awaited_once_with(bot.client, room.room_id)
    assert bot._room_lifecycle.invited_room_ids() == {room.room_id}
    assert not is_sender_allowed_for_responder(
        event.sender,
        "agent1",
        room.room_id,
        config,
        runtime_paths_for(config),
        bot._runtime_view.agent_reply_memberships,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed_agent", "expect_notice"),
    [("agent2", True), ("agent1", False), (None, False)],
    ids=["unlisted-in-managed-room", "listed-in-managed-room", "ad-hoc-room"],
)
async def test_agent_explains_joining_a_managed_room_it_cannot_answer_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    listed_agent: str | None,
    expect_notice: bool,
) -> None:
    """An invite into a managed room that does not list the agent ends with a one-time explanation."""
    room_id = "!managed:localhost"
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(display_name="Agent 1", rooms=[room_id] if listed_agent == "agent1" else []),
                "agent2": AgentConfig(display_name="Agent 2", rooms=[room_id] if listed_agent == "agent2" else []),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()
    send_response = AsyncMock(return_value="$notice")
    install_send_response_mock(bot, send_response)
    monkeypatch.setattr(
        "mindroom.matrix.client_room_admin.join_room",
        AsyncMock(return_value=RoomJoinOutcome.JOINED),
    )
    room = MagicMock(room_id=room_id)
    room.canonical_alias = None

    await _handle_invite(bot, room, MagicMock(sender="@inviter:localhost"))

    if not expect_notice:
        send_response.assert_not_awaited()
        return
    send_response.assert_awaited_once()
    kwargs = send_response.await_args.kwargs
    assert kwargs["target"].room_id == room_id
    assert kwargs["target"].resolved_thread_id is None
    assert kwargs["response_text"] == (
        "This room is managed in the MindRoom configuration, and I'm not one of its agents, so I can't answer here. "
        "To talk to me, create a new room and invite me. In this room, you can ask Agent 2."
    )


@pytest.mark.asyncio
async def test_managed_room_notice_is_not_repeated_when_reconciling_a_joined_invite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Re-handling an invite the agent already joined must not post the note again."""
    room_id = "!managed:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(display_name="Agent 1"),
                "agent2": AgentConfig(display_name="Agent 2", rooms=[room_id]),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()
    bot.client.rooms = {}
    send_response = AsyncMock(return_value="$notice")
    install_send_response_mock(bot, send_response)
    monkeypatch.setattr(
        "mindroom.matrix.client_room_admin.join_room",
        AsyncMock(return_value=RoomJoinOutcome.JOINED),
    )
    room = MagicMock(room_id=room_id)
    room.canonical_alias = None
    inviter = MagicMock(sender="@inviter:localhost")

    await _handle_invite(bot, room, inviter)
    assert room_id in bot.client.rooms
    await _handle_invite(bot, room, inviter)

    send_response.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_managed_room_notice_stays_silent_for_inviters_the_agent_does_not_accept(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The join note speaks only to inviters who may address the agent."""
    room_id = "!managed:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(display_name="Agent 1"),
                "agent2": AgentConfig(display_name="Agent 2", rooms=[room_id]),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()
    send_response = AsyncMock(return_value="$notice")
    install_send_response_mock(bot, send_response)
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    room = MagicMock(room_id=room_id)
    room.canonical_alias = None

    await _handle_invite(bot, room, MagicMock(sender="@inviter:localhost"))

    join_room.assert_awaited_once()
    send_response.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("policy", "access_users", "expected_join"),
    [
        (["@inviter:localhost"], [], True),
        (["@someone-else:localhost"], ["@inviter:localhost"], False),
    ],
    ids=["invite-policy-allows-access-denies", "invite-policy-denies-access-allows"],
)
async def test_team_invitation_policy_is_independent_of_conversation_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    policy: list[str],
    access_users: list[str],
    expected_join: bool,
) -> None:
    """Team invitation admission must not reuse its post-join conversation policy."""
    sender = "@inviter:localhost"
    team_name = "reviewers"
    config = bind_runtime_paths(
        Config(
            agents={"research": AgentConfig(display_name="Research")},
            teams={
                team_name: TeamConfig(
                    display_name="Reviewers",
                    role="Review work",
                    agents=["research"],
                    accept_invites=policy,
                    access=ResponderAccessConfig(
                        current_room_members=False,
                        members_of_rooms=[],
                        users=access_users,
                    ),
                ),
            },
        ),
        test_runtime_paths(tmp_path),
    )
    team_user = AgentMatrixUser(
        agent_name=team_name,
        user_id="@mindroom_reviewers:localhost",
        display_name="Reviewers",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(
        agent_user=team_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = make_matrix_client_mock(user_id=team_user.user_id)
    bot.client.rooms = {}
    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    room = MagicMock(room_id="!team-invited:localhost", canonical_alias=None)
    event = MagicMock(sender=sender)

    await _handle_invite(bot, room, event)

    assert join_room.await_count == int(expected_join)
    assert (room.room_id in bot._room_lifecycle.invited_room_ids()) is expected_join


@pytest.mark.asyncio
async def test_unknown_entity_refuses_invite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Entities removed from config should reject new invites."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    room = MagicMock(room_id="!invited-room:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@user:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_not_awaited()
    assert not _invited_rooms_path(config, "agent1").exists()


@pytest.mark.asyncio
async def test_agent_persists_non_dm_invited_room(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Opted-in agents should persist non-DM invited rooms after joining."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)

    room = MagicMock(room_id="!project-room:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@user:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_awaited_once_with(bot.client, "!project-room:localhost")
    assert bot._room_lifecycle.invited_room_ids() == {"!project-room:localhost"}
    assert _invited_rooms_path(config, "agent1").read_text(encoding="utf-8") == '[\n  "!project-room:localhost"\n]\n'


@pytest.mark.asyncio
async def test_agent_invite_does_not_auto_add_router_to_ad_hoc_room(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ad-hoc invites should stay agent-scoped unless the router already manages the room."""
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    runtime = ready_runtime(config, runtime_paths_for(config))
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="agent1",
            user_id="@mindroom_agent1:localhost",
            display_name="Agent 1",
            password=TEST_PASSWORD,
        ),
        orchestrator=runtime,
    )
    install_runtime_journal_support(bot)
    bot.client = make_matrix_client_mock(user_id="@mindroom_agent1:localhost")
    bot.client.rooms = {}

    router_bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="Router",
            password=TEST_PASSWORD,
        ),
        orchestrator=runtime,
    )
    router_bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
    router_bot._room_lifecycle.join_configured_rooms = AsyncMock()

    join_room = AsyncMock(return_value=RoomJoinOutcome.JOINED)
    invite_router = AsyncMock(return_value=True)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", join_room)
    monkeypatch.setattr("mindroom.orchestration.rooms.invite_to_room", invite_router)

    room = MagicMock(room_id="!project-room:localhost")
    room.canonical_alias = None
    event = MagicMock(sender="@user:localhost")

    await _handle_invite(bot, room, event)

    join_room.assert_awaited_once_with(bot.client, "!project-room:localhost")
    invite_router.assert_not_awaited()
    router_bot._room_lifecycle.join_configured_rooms.assert_not_awaited()
    assert router_bot._room_lifecycle.invited_room_ids() == set()
    assert _invited_rooms_path(config, ROUTER_AGENT_NAME).exists() is False


@pytest.mark.asyncio
async def test_leave_unconfigured_rooms_preserves_persisted_invited_room(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cleanup should preserve one previously invited non-DM room."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                    rooms=["!configured-room:localhost"],
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    invited_rooms_path = _invited_rooms_path(config, "agent1")
    invited_rooms_path.parent.mkdir(parents=True, exist_ok=True)
    invited_rooms_path.write_text('[\n  "!invited-room:localhost"\n]\n', encoding="utf-8")
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!configured-room:localhost"],
    )
    install_runtime_journal_support(bot)
    bot.client = AsyncMock(rooms={})

    left_room_ids: list[str] = []

    async def mock_leave_non_dm_rooms(
        _client: AsyncMock,
        room_ids: list[str],
        *,
        leave_room_action: Callable[[str], Awaitable[bool]] | None = None,
    ) -> list[str]:
        left_room_ids.extend(room_ids)
        del leave_room_action
        return room_ids

    monkeypatch.setattr(
        "mindroom.bot_room_lifecycle.get_joined_rooms",
        AsyncMock(
            return_value=[
                "!configured-room:localhost",
                "!invited-room:localhost",
                "!old-room:localhost",
            ],
        ),
    )
    monkeypatch.setattr("mindroom.bot_room_lifecycle.leave_non_dm_rooms", mock_leave_non_dm_rooms)

    await bot._room_lifecycle.leave_unconfigured_rooms()

    assert bot._room_lifecycle.invited_room_ids() == {"!invited-room:localhost"}
    assert left_room_ids == ["!old-room:localhost"]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"\x80", "codec can't decode"),
        (b"{", "Expecting property name"),
        (b"{}", "Invalid invited-room retention file"),
        (b'["!kept:localhost", null]', "Invalid invited-room retention file"),
    ],
)
def test_corrupt_retention_stops_lifecycle_initialization(tmp_path: Path, contents: bytes, message: str) -> None:
    """Unreadable ownership records must never become an empty desired-room set."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "agent1": AgentConfig(
                    display_name="Agent 1",
                    role="Test agent",
                ),
            },
            router=RouterConfig(model="default"),
        ),
        test_runtime_paths(tmp_path),
    )
    invited_rooms_path = _invited_rooms_path(config, "agent1")
    invited_rooms_path.parent.mkdir(parents=True, exist_ok=True)
    invited_rooms_path.write_bytes(contents)
    with pytest.raises(ValueError, match=message):
        make_test_agent_bot(
            agent_user=agent_user,
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
    assert invited_rooms_path.read_bytes() == contents


@pytest.mark.parametrize("contents", [b'["!attacker:evil.example"]', b"{}"])
def test_ledgers_planted_in_a_worker_mounted_state_root_are_ignored(tmp_path: Path, contents: bytes) -> None:
    """Sandbox runners write agents/, so a room or junk planted there neither joins a room nor stops setup."""
    agent_user = AgentMatrixUser(
        agent_name="agent1",
        user_id="@mindroom_agent1:localhost",
        display_name="Agent 1",
        password=TEST_PASSWORD,
    )
    config = bind_runtime_paths(
        Config(agents={"agent1": AgentConfig(display_name="Agent 1", role="Test agent")}),
        test_runtime_paths(tmp_path),
    )
    planted = agent_state_root_path(runtime_paths_for(config).storage_root, "agent1")
    planted.mkdir(parents=True)
    (planted / "invited_rooms.json").write_bytes(contents)
    (planted / "pending_room_invites.json").write_text('{"!attacker:evil.example": "@attacker:evil.example"}')

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
    )

    assert bot._room_lifecycle.invited_room_ids() == set()
    assert bot._room_lifecycle._pending_room_invites == {}


def test_repeated_invited_room_reads_resolve_the_record_path_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Call-room checks read invited rooms for every room, so later reads only stat the record."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    resolved: list[str] = []
    resolve = agent_state_root_path

    def counting_resolve(base_storage_path: Path, agent_name: str) -> Path:
        resolved.append(agent_name)
        return resolve(base_storage_path, agent_name)

    monkeypatch.setattr(invited_rooms_store, "agent_state_root_path", counting_resolve)

    for _ in range(3):
        assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == frozenset()

    assert resolved == [ROUTER_AGENT_NAME]


def test_invited_room_reads_see_every_write_to_the_record(tmp_path: Path) -> None:
    """A read reflects the record as it is now, whether the store or anything else wrote it."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    path = _invited_rooms_path(config, ROUTER_AGENT_NAME)
    assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == frozenset()

    remember_invited_room(path, "!first:localhost")
    assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == {"!first:localhost"}

    path.write_text('["!first:localhost", "!edited:localhost"]\n', encoding="utf-8")
    assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == {"!first:localhost", "!edited:localhost"}

    path.unlink()
    assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == frozenset()

    path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME)


def test_reading_invited_rooms_after_the_store_wrote_them_parses_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Approval and call-room checks read on the event loop, so a read after the store's own write is one stat."""
    config = bind_runtime_paths(
        Config(router=RouterConfig(model="default")),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    path = _invited_rooms_path(config, ROUTER_AGENT_NAME)
    remember_invited_room(path, "!kept:localhost")
    loads: list[Path] = []
    load = invited_rooms_store.load_invited_rooms

    def record_load(loaded: Path) -> set[str]:
        loads.append(loaded)
        return load(loaded)

    monkeypatch.setattr("mindroom.matrix.invited_rooms_store.load_invited_rooms", record_load)

    assert read_invited_rooms(runtime_paths, config, ROUTER_AGENT_NAME) == {"!kept:localhost"}
    assert loads == []


@pytest.mark.asyncio
async def test_an_invite_can_carry_a_reason_the_invitee_reads() -> None:
    """A reason travels in the invite itself, which nio's own invite call cannot send."""
    client = make_matrix_client_mock()
    client.access_token = "token"  # noqa: S105 - a fake access token
    client._send = AsyncMock(return_value=nio.RoomInviteResponse())
    assert await invite_to_room(client, "!room:localhost", "@dana:other.org", reason="Find a slot")
    _method, path, _data = nio.Api.room_invite("token", "!room:localhost", "@dana:other.org")
    client._send.assert_awaited_once_with(
        nio.RoomInviteResponse,
        "POST",
        path,
        json.dumps({"user_id": "@dana:other.org", "reason": "Find a slot"}, separators=(",", ":")),
    )
    client.room_invite.assert_not_awaited()
