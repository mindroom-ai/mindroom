"""Tests for Matrix room-member hook emission."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from mindroom.config.agent import AgentConfig, RoomConfig
from mindroom.config.main import Config
from mindroom.config.personal_rooms import PersonalRoomsConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal import membership_hooks
from mindroom.event_journal.models import DepartureSource, EventClass, EventKind
from mindroom.hooks.context import RoomMemberJoinedContext, RoomMemberLeftContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_ROOM_MEMBER_JOINED, EVENT_ROOM_MEMBER_LEFT
from mindroom.matrix.personal_rooms import PersonalRoomService
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.config_updates import configured_entity_names
from mindroom.requester_identity import mindroom_user_id
from tests.bot_helpers import _hook_plugin as _plugin
from tests.bot_helpers import make_test_agent_bot
from tests.identity_helpers import persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event
from tests.journal_membership_helpers import admit_room_membership
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, test_runtime_paths
from tests.support.common import TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.store import PrincipalStore
    from tests.runtime_fakes import ReadyRuntime


_LOBBY_ID = "!lobby:localhost"


def _room(room_id: str = _LOBBY_ID) -> MagicMock:
    room = MagicMock()
    room.room_id = room_id
    room.canonical_alias = "#lobby:localhost"
    return room


# The entity that stewards every room of the running case: the owner account, or an agent in rooms without the owner.
_STEWARD = ROUTER_AGENT_NAME


@pytest.fixture(autouse=True, params=[ROUTER_AGENT_NAME, "helper"], ids=["owner_is_steward", "agent_is_steward"])
def _steward(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every case with the owner account as steward, and with an agent as steward and no owner in the room."""
    monkeypatch.setattr(sys.modules[__name__], "_STEWARD", request.param)


def _user(name: str) -> AgentMatrixUser:
    return AgentMatrixUser(
        agent_name=name,
        user_id=f"@mindroom_{name}:localhost",
        display_name=name.title(),
        password=TEST_PASSWORD,
    )


def _room_member_event(
    *,
    event_id: str = "$join",
    user_id: str = "@alice:localhost",
    sender: str | None = None,
    membership: str = "join",
    prev_membership: str | None = "leave",
    display_name: str | None = "Alice",
    avatar_url: str | None = "mxc://localhost/alice",
    prev_display_name: str | None = None,
    prev_avatar_url: str | None = None,
) -> nio.RoomMemberEvent:
    content: dict[str, object] = {"membership": membership}
    if display_name is not None:
        content["displayname"] = display_name
    if avatar_url is not None:
        content["avatar_url"] = avatar_url
    raw_event: dict[str, object] = {
        "type": "m.room.member",
        "event_id": event_id,
        "sender": sender or user_id,
        "state_key": user_id,
        "origin_server_ts": 1,
        "content": content,
    }
    if prev_membership is not None:
        prev_content: dict[str, object] = {"membership": prev_membership}
        if prev_display_name is not None:
            prev_content["displayname"] = prev_display_name
        if prev_avatar_url is not None:
            prev_content["avatar_url"] = prev_avatar_url
        raw_event["unsigned"] = {"prev_content": prev_content}
    event = nio.RoomMemberEvent.from_dict(raw_event)
    assert isinstance(event, nio.RoomMemberEvent)
    return event


def _steward_bot(
    tmp_path: Path,
    *,
    bot_accounts: list[str] | None = None,
    mindroom_user: dict[str, str] | None = None,
    in_lobby: bool = False,
    personal_rooms: PersonalRoomsConfig | None = None,
) -> AgentBot:
    """Build the bot that stewards every room of the running case."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper", rooms=["lobby"] if in_lobby else [])},
            rooms={"lobby": RoomConfig()} if in_lobby else {},
            personal_rooms=personal_rooms,
            bot_accounts=bot_accounts or [],
            mindroom_user=mindroom_user,
        ),
        runtime_paths,
    )
    persist_entity_accounts(
        config,
        runtime_paths,
        usernames={ROUTER_AGENT_NAME: "mindroom_router", "helper": "mindroom_helper"},
    )
    if in_lobby:
        update_matrix_state(
            runtime_paths,
            lambda state: state.add_room("lobby", _LOBBY_ID, "#lobby:localhost", "Lobby"),
        )
    bot = make_test_agent_bot(
        _user(_STEWARD),
        config=config,
        runtime_paths=runtime_paths,
        rooms=[_LOBBY_ID] if in_lobby else [],
    )
    bot.orchestrator.steward = _STEWARD
    return _connect(bot)


def _connect(bot: AgentBot) -> AgentBot:
    install_runtime_journal_support(bot)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.homeserver = "http://localhost:8008"
    bot._first_sync_done = True
    return bot


def _other_bot(steward: AgentBot) -> AgentBot:
    """Build the case's other entity, which stewards no room, in the steward's runtime."""
    name = "helper" if _STEWARD == ROUTER_AGENT_NAME else ROUTER_AGENT_NAME
    return _connect(make_test_agent_bot(_user(name), rooms=steward.rooms.copy(), orchestrator=steward.orchestrator))


def _configured_bystander(steward: AgentBot) -> AgentBot:
    """Require startup to select both members of the replay pair."""
    assert configured_entity_names(steward.config) == [ROUTER_AGENT_NAME, "helper"]
    return _other_bot(steward)


def _lobby_pair(tmp_path: Path, *, onboarding: bool = False) -> tuple[AgentBot, AgentBot]:
    """Build the steward and bystander in one configured lobby."""
    personal_rooms = PersonalRoomsConfig(agent="helper", onboarding_rooms=["lobby"]) if onboarding else None
    steward = _steward_bot(tmp_path, in_lobby=True, personal_rooms=personal_rooms)
    return steward, _configured_bystander(steward)


async def _admit_member(bot: AgentBot, room: nio.MatrixRoom, event: nio.RoomMemberEvent) -> None:
    """Persist a live membership event for one principal."""
    await admit_dispatch_event(bot._journal_dispatcher, room, event, EventKind.ROOM_LIFECYCLE, EventClass.ACTIONABLE)


async def _dispatch_member(bot: AgentBot, room: nio.MatrixRoom, event: nio.RoomMemberEvent) -> None:
    """Provide the durable source that production callbacks always receive."""
    await _admit_member(bot, room, event)
    await bot._on_room_member(room, event)


def test_room_member_joined_is_a_builtin_hook_event() -> None:
    """room:member_joined should be accepted as a built-in hook event."""

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        del ctx

    registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])

    assert registry.has_hooks(EVENT_ROOM_MEMBER_JOINED)


def test_room_member_left_is_a_builtin_hook_event() -> None:
    """room:member_left should be accepted as a built-in hook event."""
    event_name = EVENT_ROOM_MEMBER_LEFT
    context_type = RoomMemberLeftContext

    @hook(event_name)
    async def left(ctx: object) -> None:
        assert isinstance(ctx, context_type)

    registry = HookRegistry.from_plugins([_plugin("personal-room-reinvite", [left])])

    assert registry.has_hooks(event_name)


@pytest.mark.asyncio
async def test_router_emits_room_member_joined_once_per_room_user(tmp_path: Path) -> None:
    """The router should emit one onboarding hook per room/user pair."""
    seen: list[RoomMemberJoinedContext] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    room = _room()

    await _dispatch_member(bot, room, _room_member_event(event_id="$join1"))
    await _dispatch_member(bot, room, _room_member_event(event_id="$join2"))

    assert len(seen) == 1
    context = seen[0]
    assert context.agent_name == _STEWARD
    assert context.room_id == "!lobby:localhost"
    assert context.event_id == "$join1"
    assert context.user_id == "@alice:localhost"
    assert context.sender_id == "@alice:localhost"
    assert context.membership == "join"
    assert context.prev_membership == "leave"
    assert context.display_name == "Alice"
    assert context.avatar_url == "mxc://localhost/alice"
    # The homeserver admin API stays owner-backed, so a room without the owner account has none.
    assert (context.matrix_admin is not None) == (_STEWARD == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
async def test_router_emits_room_member_left_for_human_self_leave(tmp_path: Path) -> None:
    """The router should expose an exact human join-to-leave self-transition."""
    seen: list[RoomMemberLeftContext] = []

    @hook(EVENT_ROOM_MEMBER_LEFT)
    async def left(ctx: RoomMemberLeftContext) -> None:
        seen.append(ctx)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("personal-room-reinvite", [left])],
    )

    await _dispatch_member(
        bot,
        _room("!personal:localhost"),
        _room_member_event(
            event_id="$leave1",
            membership="leave",
            prev_membership="join",
            display_name=None,
            avatar_url=None,
            prev_display_name="Alice",
            prev_avatar_url="mxc://localhost/alice",
        ),
    )

    assert len(seen) == 1
    context = seen[0]
    assert context.agent_name == _STEWARD
    assert context.room_id == "!personal:localhost"
    assert context.event_id == "$leave1"
    assert context.user_id == "@alice:localhost"
    assert context.sender_id == "@alice:localhost"
    assert context.membership == "leave"
    assert context.prev_membership == "join"
    assert context.display_name == "Alice"
    assert context.avatar_url == "mxc://localhost/alice"
    # The homeserver admin API stays owner-backed, so a room without the owner account has none.
    assert (context.matrix_admin is not None) == (_STEWARD == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
async def test_router_dispatches_recovered_room_member_self_leave_once(tmp_path: Path) -> None:
    """An unsettled recovered leave remains owed work and settles exactly once."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_LEFT)
    async def left(ctx: RoomMemberLeftContext) -> None:
        seen.append(ctx.event_id)

    bot = _steward_bot(tmp_path)
    room = _room("!personal:localhost")
    bot.client.rooms = {room.room_id: room}
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("personal-room-reinvite", [left])],
    )
    event = _room_member_event(
        event_id="$recovered-leave",
        membership="leave",
        prev_membership="join",
    )
    await admit_dispatch_event(
        bot._journal_dispatcher,
        room,
        event,
        EventKind.ROOM_LIFECYCLE,
        EventClass.ACTIONABLE,
    )

    await bot._journal_dispatcher.drain_once()
    await bot._journal_dispatcher.drain_once()

    assert seen == ["$recovered-leave"]
    assert not await bot._journal_dispatcher.store.is_pending("$recovered-leave")


@pytest.mark.asyncio
async def test_router_ignores_non_human_or_non_self_room_member_leaves(tmp_path: Path) -> None:
    """Joins, kicks, bans, uncertain history, and configured bots are not self-leaves."""
    seen: list[RoomMemberLeftContext] = []

    @hook(EVENT_ROOM_MEMBER_LEFT)
    async def left(ctx: RoomMemberLeftContext) -> None:
        seen.append(ctx)

    bot = _steward_bot(tmp_path, bot_accounts=["@service:localhost"])
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("personal-room-reinvite", [left])],
    )
    room = _room("!personal:localhost")

    events = (
        _room_member_event(event_id="$join", membership="join", prev_membership="leave"),
        _room_member_event(
            event_id="$kick",
            membership="leave",
            prev_membership="join",
            sender="@admin:localhost",
        ),
        _room_member_event(
            event_id="$ban",
            membership="ban",
            prev_membership="join",
            sender="@admin:localhost",
        ),
        _room_member_event(event_id="$unknown", membership="leave", prev_membership=None),
        _room_member_event(
            event_id="$service-leave",
            user_id="@service:localhost",
            membership="leave",
            prev_membership="join",
        ),
    )
    for event in events:
        await _dispatch_member(bot, room, event)

    assert seen == []


@pytest.mark.asyncio
async def test_cancelled_room_member_hook_does_not_suppress_durable_retry(tmp_path: Path) -> None:
    """The room/user de-dup marker must follow completed hook emission."""
    attempts = 0
    entered = asyncio.Event()
    blocker = asyncio.Event()

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(_ctx: RoomMemberJoinedContext) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            entered.set()
            await blocker.wait()

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    room = _room()
    event = _room_member_event(event_id="$retry")

    first = asyncio.create_task(_dispatch_member(bot, room, event))
    await entered.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await _dispatch_member(bot, room, event)

    assert attempts == 2


@pytest.mark.asyncio
async def test_room_member_joined_supports_router_agent_scope(tmp_path: Path) -> None:
    """room:member_joined hooks should support router agent scoping."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED, agents=[ROUTER_AGENT_NAME])
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx.user_id)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])

    await _dispatch_member(bot, _room(), _room_member_event())

    assert seen == ["@alice:localhost"]


@pytest.mark.asyncio
async def test_router_emits_live_room_member_join_without_previous_membership(tmp_path: Path) -> None:
    """Live member joins can omit unsigned previous membership."""
    seen: list[RoomMemberJoinedContext] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])

    await _dispatch_member(bot, _room(), _room_member_event(event_id="$sso-autojoin", prev_membership=None))

    assert len(seen) == 1
    assert seen[0].event_id == "$sso-autojoin"
    assert seen[0].prev_membership is None


@pytest.mark.asyncio
async def test_room_member_joined_save_failure_remains_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed terminal tracking must surface so the durable obligation stays pending."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx.event_id)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    room = _room()

    def failing_write(*_args: object) -> None:
        message = "marker write interrupted"
        raise OSError(message)

    event = _room_member_event(event_id="$join")
    with monkeypatch.context() as failure:
        failure.setattr(membership_hooks, "mark_completed", failing_write)
        with pytest.raises(OSError, match="marker write interrupted"):
            await _dispatch_member(bot, room, event)

    assert seen == ["$join"]
    assert await bot.journal_principal().is_pending(event.event_id)
    await _dispatch_member(bot, room, event)
    assert seen == ["$join", "$join"]


@pytest.mark.asyncio
async def test_room_member_joined_deduplicates_concurrent_same_user_marking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent duplicate joins should still emit one hook payload."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx.event_id)

    bot = _steward_bot(tmp_path)
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    room = _room()
    save_started = asyncio.Event()
    release_save = asyncio.Event()
    principal_type = type(bot.journal_principal())
    original_save = principal_type.mark_room_member_join_completed

    async def delayed_save(store: PrincipalStore, room_id: str, user_id: str) -> None:
        save_started.set()
        await release_save.wait()
        await original_save(store, room_id, user_id)

    monkeypatch.setattr(principal_type, "mark_room_member_join_completed", delayed_save)

    first_task: asyncio.Task[None] | None = None
    second_task: asyncio.Task[None] | None = None
    try:
        first_task = asyncio.create_task(
            _dispatch_member(bot, room, _room_member_event(event_id="$join1")),
        )
        await asyncio.wait_for(save_started.wait(), timeout=2.0)
        second_task = asyncio.create_task(
            _dispatch_member(bot, room, _room_member_event(event_id="$join2")),
        )
        await asyncio.sleep(0.05)
        release_save.set()

        await asyncio.gather(first_task, second_task)
    finally:
        release_save.set()
        pending = [task for task in (first_task, second_task) if task is not None and not task.done()]
        if pending:
            await asyncio.wait(pending, timeout=1.0)
        pending = [task for task in (first_task, second_task) if task is not None and not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    assert seen == ["$join1"]


@pytest.mark.asyncio
async def test_room_member_joined_ignores_bot_accounts_and_agents(tmp_path: Path) -> None:
    """Configured bots and internal MindRoom users should not trigger human onboarding hooks."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx.user_id)

    bot = _steward_bot(
        tmp_path,
        bot_accounts=["@bridge:localhost"],
        mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"},
    )
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    internal_user_id = mindroom_user_id(bot.config, bot.runtime_paths)
    assert internal_user_id is not None

    await _dispatch_member(bot, _room(), _room_member_event(event_id="$bridge", user_id="@bridge:localhost"))
    await _dispatch_member(bot, _room(), _room_member_event(event_id="$agent", user_id=bot.agent_user.user_id))
    await _dispatch_member(bot, _room(), _room_member_event(event_id="$internal", user_id=internal_user_id))

    assert seen == []


@pytest.mark.asyncio
async def test_non_steward_bots_do_not_emit_room_member_joined(tmp_path: Path) -> None:
    """Only the room's steward should emit room-member join hooks."""
    seen: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        seen.append(ctx.user_id)

    bot = _other_bot(_steward_bot(tmp_path))
    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])

    await _dispatch_member(bot, cast("nio.MatrixRoom", _room()), _room_member_event())

    assert seen == []


_CHANGES = pytest.mark.parametrize(
    ("event_name", "membership", "prev_membership"),
    [(EVENT_ROOM_MEMBER_JOINED, "join", "leave"), (EVENT_ROOM_MEMBER_LEFT, "leave", "join")],
)


def _recording(bot: AgentBot, event_name: str) -> list[str]:
    """Register a hook for one membership event and return the names of the entities that ran it."""
    seen: list[str] = []

    @hook(event_name)
    async def changed(ctx: RoomMemberJoinedContext | RoomMemberLeftContext) -> None:
        seen.append(ctx.agent_name)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [changed])])
    return seen


async def _assert_member_copy_settled(bot: AgentBot, event: nio.RoomMemberEvent) -> None:
    principal = bot.journal_principal()
    assert await principal.is_settled(event.event_id)
    settled = await principal.load_event(event.event_id)
    assert settled is not None
    assert settled.source == {}


async def _close_journal(bot: AgentBot) -> None:
    """Close the runtime's journal and release its shared lease."""
    runtime = cast("ReadyRuntime", bot.orchestrator)
    journal, runtime._open_journal = runtime._open_journal, None
    if journal is not None:
        await journal.close()


@pytest.mark.asyncio
@_CHANGES
async def test_member_joined_runs_once_when_steward_changes(
    tmp_path: Path,
    event_name: str,
    membership: str,
    prev_membership: str,
) -> None:
    """A bot that becomes the room's steward does not run a hook again for an event the earlier steward took."""
    first = _steward_bot(tmp_path)
    second = _other_bot(first)
    seen = _recording(first, event_name)
    room = cast("nio.MatrixRoom", _room())
    event = _room_member_event(event_id="$change", membership=membership, prev_membership=prev_membership)

    await _dispatch_member(first, room, event)
    first.orchestrator.steward = second.agent_name
    await _dispatch_member(second, room, event)

    assert seen == [_STEWARD]


@pytest.mark.asyncio
@_CHANGES
async def test_saved_claim_owner_replays_its_membership_event_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    membership: str,
    prev_membership: str,
) -> None:
    """Bystander-first delivery leaves the hook and unknown-prior onboarding owed to the original principal."""
    steward, other = _lobby_pair(tmp_path, onboarding=True)
    ensure = AsyncMock(return_value=None)
    monkeypatch.setattr(PersonalRoomService, "ensure", ensure)
    seen = _recording(steward, event_name)
    room = nio.MatrixRoom(_LOBBY_ID, steward.matrix_id.full_id)
    event = _room_member_event(membership=membership, prev_membership=None if membership == "join" else prev_membership)
    journal = steward.orchestrator.event_journal_store()
    try:
        await _admit_member(steward, room, event)
        await _admit_member(other, room, event)
        assert await other._journal_dispatcher.drain_once() == 1
        assert seen == []
        ensure.assert_not_awaited()
        assert await journal.room_event_owner(room.room_id, event.event_id, f"hook:{event_name}") == steward.agent_name
        await _assert_member_copy_settled(other, event)
        assert await steward.journal_principal().is_pending(event.event_id)
    finally:
        await _close_journal(steward)

    restarted = _connect(
        make_test_agent_bot(
            steward.agent_user,
            config=steward.config,
            runtime_paths=steward.runtime_paths,
            rooms=steward.rooms.copy(),
        ),
    )
    replacement_steward = _configured_bystander(restarted)
    restarted.orchestrator.steward = replacement_steward.agent_name
    restarted.orchestrator.hook_registry_state.registry = steward.orchestrator.hook_registry
    try:
        assert await replacement_steward._journal_dispatcher.drain_once() == 0
        assert seen == []
        assert await restarted._journal_dispatcher.drain_once() == 1
        assert await restarted._journal_dispatcher.drain_once() == 0
        assert seen == [steward.agent_name]
        await _assert_member_copy_settled(restarted, event)
        if membership == "join":
            assert [attempt.args for attempt in ensure.await_args_list] == [
                (event.state_key, room.room_id, restarted.client),
            ]
        else:
            ensure.assert_not_awaited()
    finally:
        await _close_journal(restarted)


@pytest.mark.asyncio
@_CHANGES
async def test_hook_is_lost_when_the_claims_owner_never_receives_the_event(
    tmp_path: Path,
    event_name: str,
    membership: str,
    prev_membership: str,
) -> None:
    """The only admitted copy settles without running the hook or retaining input for a later steward."""
    steward, other = _lobby_pair(tmp_path)
    seen = _recording(steward, event_name)
    room = nio.MatrixRoom(_LOBBY_ID, other.matrix_id.full_id)
    event = _room_member_event(membership=membership, prev_membership=prev_membership)
    journal = steward.orchestrator.event_journal_store()
    try:
        await _admit_member(other, room, event)
        assert await other._journal_dispatcher.drain_once() == 1
        assert await journal.room_event_owner(room.room_id, event.event_id, f"hook:{event_name}") == steward.agent_name
        assert await steward.journal_principal().load_event(event.event_id) is None
        await _assert_member_copy_settled(other, event)

        steward.orchestrator.steward = other.agent_name
        await _admit_member(other, room, event)
        assert await other._journal_dispatcher.drain_once() == 0
        await _assert_member_copy_settled(other, event)
        assert seen == []
    finally:
        await _close_journal(steward)


async def _admit_departure_on_room_leave(bot: AgentBot, room_id: str) -> None:
    """Have the mock transport admit the producer's leave observation before returning success."""
    principal = bot.journal_principal()
    await admit_room_membership(principal, room_id, "join")
    client = cast("AsyncMock", bot.client)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room_id])

    async def leave(leaving_room_id: str) -> nio.RoomLeaveResponse:
        await admit_room_membership(principal, leaving_room_id, "leave", source=DepartureSource.LOCAL)
        return nio.RoomLeaveResponse()

    client.room_leave.side_effect = leave


async def _remove_while_hook_is_blocked(steward: AgentBot, room_id: str, release: asyncio.Event) -> None:
    removing = asyncio.create_task(steward.orchestrator.fleet.remove({steward.agent_name}))
    try:
        assert await asyncio.wait_for(asyncio.shield(removing), timeout=5) == set()
        assert steward.agent_name not in steward.orchestrator.agent_bots
        assert await steward.journal_principal().active_membership_epoch(room_id) is None
    finally:
        # If removal wrongly waits for the hook, unblock it only after the timeout so teardown can finish.
        release.set()
        await removing


@pytest.mark.asyncio
@pytest.mark.parametrize("_steward", ["helper"], indirect=True)
@pytest.mark.parametrize("offline", [False, True], ids=["reload_removal", "removed_while_stopped"])
@_CHANGES
async def test_removing_claim_owner_leaves_only_its_copy_replayable(
    tmp_path: Path,
    offline: bool,
    event_name: str,
    membership: str,
    prev_membership: str,
) -> None:
    """Removal can finish with an unfinished hook, but the surviving bot cannot replay it from its own journal."""
    entered = asyncio.Event()
    release = asyncio.Event()
    seen: list[str] = []

    # Removal must stop the hook before its own timeout can unblock it.
    @hook(event_name, timeout_ms=10_000)
    async def changed(ctx: RoomMemberJoinedContext | RoomMemberLeftContext) -> None:
        if ctx.agent_name == _STEWARD:
            entered.set()
            await release.wait()
        seen.append(ctx.agent_name)

    steward, other = _lobby_pair(tmp_path)
    runtime = steward.orchestrator
    runtime.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [changed])])
    room = nio.MatrixRoom(_LOBBY_ID, steward.matrix_id.full_id)
    event = _room_member_event(membership=membership, prev_membership=prev_membership)
    dispatcher = steward._journal_dispatcher
    try:
        if not offline:
            await _admit_departure_on_room_leave(steward, room.room_id)
        await _admit_member(other, room, event)
        assert await other._journal_dispatcher.drain_once() == 1
        await _admit_member(steward, room, event)
        dispatcher.start()
        await asyncio.wait_for(entered.wait(), timeout=5)

        if offline:
            await dispatcher.stop()
            await _close_journal(steward)
            config = runtime.config.model_copy(update={"agents": {}})
            assert configured_entity_names(config) == [other.agent_name]
            other = _connect(
                make_test_agent_bot(
                    other.agent_user,
                    config=config,
                    runtime_paths=runtime.runtime_paths,
                    rooms=other.rooms.copy(),
                ),
            )
            other.orchestrator.hook_registry_state.registry = runtime.hook_registry
            await other.orchestrator._end_unconfigured_entity_replies(config)
        else:
            await _remove_while_hook_is_blocked(steward, room.room_id, release)

        other.orchestrator.steward = other.agent_name
        journal = other.orchestrator.event_journal_store()
        owner_store = journal.principal(steward.journal_principal().principal_id)
        assert await owner_store.is_pending(event.event_id)
        pending = await owner_store.load_event(event.event_id)
        assert pending is not None
        assert pending.source == event.source
        assert await journal.room_event_owner(room.room_id, event.event_id, f"hook:{event_name}") == steward.agent_name
        await _assert_member_copy_settled(other, event)
        assert await other._journal_dispatcher.drain_once() == 0
        assert seen == []
    finally:
        release.set()
        await dispatcher.stop()
        await _close_journal(other)


@pytest.mark.asyncio
async def test_claimed_hook_cancelled_before_it_ran_is_retried_by_its_owner_after_a_handover(tmp_path: Path) -> None:
    """The bot that holds an event's claim runs the hook on its retry, though another bot is the steward by then."""
    attempts: list[str] = []

    @hook(EVENT_ROOM_MEMBER_JOINED)
    async def joined(ctx: RoomMemberJoinedContext) -> None:
        attempts.append(ctx.agent_name)
        if len(attempts) == 1:
            raise asyncio.CancelledError

    steward = _steward_bot(tmp_path)
    other = _other_bot(steward)
    steward.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("onboarding", [joined])])
    room = cast("nio.MatrixRoom", _room())
    event = _room_member_event(event_id="$retry")

    with pytest.raises(asyncio.CancelledError):
        await _dispatch_member(steward, room, event)
    steward.orchestrator.steward = other.agent_name
    await _dispatch_member(other, room, event)
    await _dispatch_member(steward, room, event)

    assert attempts == [_STEWARD, _STEWARD]


@pytest.mark.asyncio
async def test_rejoin_with_unknown_prior_membership_does_not_repeat_hook_or_onboarding_after_steward_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settled first join suppresses a later rejoin with unknown prior membership on the new steward."""
    steward, other = _lobby_pair(tmp_path, onboarding=True)
    ensure = AsyncMock(return_value=None)
    monkeypatch.setattr(PersonalRoomService, "ensure", ensure)
    seen = _recording(steward, EVENT_ROOM_MEMBER_JOINED)
    room = nio.MatrixRoom(_LOBBY_ID, steward.matrix_id.full_id)
    first_join = _room_member_event(event_id="$join1", prev_membership=None)
    leave = _room_member_event(event_id="$leave", membership="leave", prev_membership="join")
    rejoin = _room_member_event(event_id="$join2", prev_membership=None)
    try:
        for bot in (other, steward):
            await _admit_member(bot, room, first_join)
            assert await bot._journal_dispatcher.drain_once() == 1
        assert seen == [_STEWARD]
        ensure.assert_awaited_once()

        steward.orchestrator.steward = other.agent_name
        await _admit_member(other, room, leave)
        await _admit_member(other, room, rejoin)
        assert await other._journal_dispatcher.drain_once() == 2
        await _assert_member_copy_settled(other, rejoin)
        assert seen == [_STEWARD]
        ensure.assert_awaited_once()
    finally:
        await _close_journal(steward)


@pytest.mark.asyncio
async def test_onboarding_join_runs_on_the_claims_saved_owner_after_a_handover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lobby join first dispatched by a bystander is onboarded once, by the steward of then, with no hook registered."""
    steward = _steward_bot(tmp_path)
    other = _other_bot(steward)
    steward.config.personal_rooms = PersonalRoomsConfig(agent="helper", onboarding_rooms=["!lobby:localhost"])
    ensure = AsyncMock(return_value=None)
    monkeypatch.setattr(PersonalRoomService, "ensure", ensure)
    room = cast("nio.MatrixRoom", _room())
    join = _room_member_event(event_id="$join", prev_membership=None)

    await _dispatch_member(other, room, join)
    ensure.assert_not_awaited()
    steward.orchestrator.steward = other.agent_name
    await _dispatch_member(steward, room, join)
    ensure.assert_awaited_once()
    await _dispatch_member(other, room, join)

    assert [attempt.args for attempt in ensure.await_args_list] == [("@alice:localhost", room.room_id, steward.client)]
