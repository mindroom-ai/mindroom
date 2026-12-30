"""Sliding settings and room changes reach the owned durable session."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, create_autospec
from uuid import uuid4

import nio
import pytest
from nio.durable import DurableSync, DurableSyncConfig, SlidingSyncConfig, open_durable_sync
from pydantic import ValidationError

from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.matrix.state import MatrixState
from mindroom.matrix.sync_loop import bot_ingestion_config, subscribe_sliding_rooms
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from tests.matrix_state_helpers import save_matrix_state
from tests.threading_helpers import ThreadingBehaviorTestBase

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["classic", "sliding"])
async def test_subscriptions_add_each_joined_room_whose_state_nio_still_awaits(mode: str) -> None:
    """A joined room stays subscribed until its baseline arrives, even if it can already send."""
    config = Config.model_validate({"matrix_sync": {"mode": mode, "sliding_timeline_limit": 3}})
    session = create_autospec(DurableSync, instance=True)
    awaited, rejoined, sendable, left = (f"!{kind}:example.org" for kind in ("awaited", "rejoined", "sendable", "left"))
    session.client = SimpleNamespace(
        rooms={
            room_id: nio.MatrixRoom(room_id, "@bot:example.org", encrypted=room_id in {rejoined, sendable})
            for room_id in (awaited, rejoined, sendable, left)
        },
    )
    session.config = DurableSyncConfig(sliding=SlidingSyncConfig())
    session._metadata = {rejoined: {"baseline": False}, sendable: {"baseline": True}}

    async def wait_for_room_ready(room_id: str) -> bool:
        if room_id == awaited:
            await asyncio.Event().wait()
        return room_id in {rejoined, sendable}

    session.wait_for_room_ready.side_effect = wait_for_room_ready

    await subscribe_sliding_rooms(session, config, lambda: ("!configured:example.org", "#alias:example.org"))

    if mode == "classic":
        session.update_sliding_subscriptions.assert_not_awaited()
        return
    subscriptions = session.update_sliding_subscriptions.await_args.args[0]
    assert set(subscriptions) == {"!configured:example.org", awaited, rejoined}
    assert subscriptions[awaited]["timeline_limit"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [False, True])
async def test_only_unobserved_intent_adds_sliding_demand(observed: bool) -> None:
    """A command interrupted before its sequence exists also needs to be observed after restart."""
    session = create_autospec(DurableSync, instance=True)
    session.client = SimpleNamespace(rooms={})
    room_id = "!off-list:example.org"
    session._read_local_intent.return_value = {"room_id": room_id} | (
        {"sequence": 1, "observed": True} if observed else {}
    )
    config = Config(matrix_sync=MatrixSyncConfig(mode="sliding"))
    await subscribe_sliding_rooms(session, config, tuple)

    assert set(session.update_sliding_subscriptions.await_args.args[0]) == (set() if observed else {room_id})


def test_sliding_config_retains_timeline_limit_and_classic_default() -> None:
    """Existing Sliding YAML remains valid while Classic remains the default."""
    configured = Config.model_validate({"matrix_sync": {"mode": "sliding", "sliding_timeline_limit": 23}})
    assert configured.matrix_sync.mode == "sliding"
    assert configured.matrix_sync.sliding_timeline_limit == 23
    assert MatrixSyncConfig().mode == "classic"
    assert MatrixSyncConfig().sliding_timeline_limit == 100
    with pytest.raises(ValidationError, match="sliding_timeline_limit"):
        MatrixSyncConfig.model_validate({"sliding_timeline_limit": 0})


def test_sliding_config_preserves_discovery_explicit_rooms_and_extensions() -> None:
    """Rooms outside discovery retain explicit windows and crypto extensions."""
    config = Config()
    config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding", sliding_timeline_limit=23)
    ingestion = bot_ingestion_config(
        config,
        agent_name="general",
        room_ids=["!outside:example.org", "#unresolved:example.org", "lobby", "!outside:example.org"],
        timeout_ms=5000,
        sync_filter={"room": {"timeline": {"limit": 50}}},
    )
    assert ingestion.sync_timeout_ms == 5000
    sliding = ingestion.sliding
    assert sliding is not None
    assert sliding.conn_id == "mindroom-general"
    room_config = {
        "timeline_limit": 23,
        "required_state": [
            ["m.room.create", ""],
            ["m.room.name", ""],
            ["m.room.topic", ""],
            ["m.room.avatar", ""],
            ["m.room.encryption", ""],
            ["m.room.member", "$LAZY"],
            ["m.space.child", "*"],
        ],
    }
    assert sliding.lists == {"mindroom": {"ranges": [[0, 99]], **room_config}}
    assert sliding.room_subscriptions == {"!outside:example.org": room_config}
    assert sliding.extensions == {
        "to_device": {"enabled": True},
        "e2ee": {"enabled": True},
        "account_data": {"enabled": True},
    }
    other = bot_ingestion_config(
        config,
        agent_name="router",
        room_ids=[],
        timeout_ms=5000,
        sync_filter={},
    )
    assert other.sliding is not None
    assert other.sliding.conn_id == "mindroom-router"


class TestSlidingBot(ThreadingBehaviorTestBase):
    """The bot updates its existing session after room resolution and joins."""

    @pytest.mark.asyncio
    async def test_ensure_sliding_room_subscription_keeps_configured_rooms(self, bot: AgentBot) -> None:
        """Subscribe to a room absent from the cache without dropping the bot's configured rooms."""
        bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
        session = create_autospec(DurableSync, instance=True)
        session.client = SimpleNamespace(rooms={})
        bot._ingestion_session = session
        dm = "!reminder:localhost"

        await bot.ensure_sliding_room_subscription(dm)

        session.update_sliding_subscriptions.assert_awaited_once()
        assert set(session.update_sliding_subscriptions.await_args.args[0]) == {*bot.rooms, dm}

    @pytest.mark.asyncio
    async def test_owned_login_receives_agent_connection_and_resolved_rooms(
        self,
        bot: AgentBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Opening before deferred joins must still use this bot's current rooms."""
        bot.config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding", sliding_timeline_limit=17)
        bot.rooms = ["!outside:example.org"]
        client = nio.AsyncClient("https://example.org", bot.agent_user.user_id, device_id="DEVICE")
        client.restore_login(bot.agent_user.user_id, "DEVICE", "token")

        async def login_owned(*_args: object, **kwargs: object) -> SimpleNamespace:
            config = kwargs["config"]
            assert isinstance(config, DurableSyncConfig)
            session = open_durable_sync(
                client,
                consumer_id=uuid4(),
                store_path=tmp_path / "sliding",
                config=config,
            )
            return SimpleNamespace(client=client, session=session)

        monkeypatch.setattr("mindroom.bot.login_agent_owned_session", login_owned)
        await bot._open_owned_matrix_client()
        session = bot._ingestion_session
        assert session is not None
        try:
            assert session._sliding is not None
            request = json.loads(session._sliding.request(0)[2])
            assert request["conn_id"] == "mindroom-general"
            assert request["room_subscriptions"]["!outside:example.org"]["timeline_limit"] == 17
        finally:
            await session.close()
            await client.close()
            bot._ingestion_session = None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["classic", "sliding"])
    async def test_ensure_rooms_refreshes_subscriptions_after_membership_changes(
        self,
        bot: AgentBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ) -> None:
        """Deferred joins and later room edits replace future subscription input."""
        bot.config.matrix_sync = MatrixSyncConfig.model_construct(mode=mode, sliding_timeline_limit=19)
        client = nio.AsyncClient("https://example.org", bot.agent_user.user_id, device_id="DEVICE")
        client.restore_login(bot.agent_user.user_id, "DEVICE", "token")
        session = open_durable_sync(
            client,
            consumer_id=uuid4(),
            store_path=tmp_path / "subscriptions",
            config=DurableSyncConfig(
                sliding=SlidingSyncConfig(room_subscriptions={"!old:example.org": {}}) if mode == "sliding" else None,
            ),
        )
        bot._ingestion_session = session
        joined = False
        left = False

        async def join_rooms() -> tuple[set[str], set[str]]:
            nonlocal joined
            bot.rooms = ["!outside:example.org", "#unresolved:example.org"]
            joined = True
            return set(), set()

        async def leave_rooms(*, joined_at_setup: set[str], handled: set[str]) -> set[str]:
            nonlocal left
            assert joined
            assert not joined_at_setup
            assert not handled
            left = True
            return set()

        monkeypatch.setattr(bot._room_lifecycle, "join_configured_rooms", join_rooms)
        monkeypatch.setattr(bot._room_lifecycle, "leave_unconfigured_rooms", leave_rooms)
        try:
            await bot.ensure_rooms()
            assert left
            if mode == "sliding":
                assert session._sliding is not None
                request = json.loads(session._sliding.request(0)[2])
                assert set(request["room_subscriptions"]) == {"!outside:example.org"}
                assert request["room_subscriptions"]["!outside:example.org"]["timeline_limit"] == 19
                assert ["m.room.member", "$LAZY"] in request["room_subscriptions"]["!outside:example.org"][
                    "required_state"
                ]
                monkeypatch.setattr(
                    bot._room_lifecycle,
                    "join_configured_rooms",
                    AsyncMock(return_value=(set(), set())),
                )
                bot.rooms = []
                await bot.ensure_rooms()
                assert json.loads(session._sliding.request(0)[2])["room_subscriptions"] == {}
            else:
                assert session.config.sliding is None
        finally:
            await session.close()
            await client.close()
            bot._ingestion_session = None

    @pytest.mark.asyncio
    async def test_runtime_room_edit_resolves_alias_and_refreshes_same_session(
        self,
        bot: AgentBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hot reload reaches rooms beyond discovery without replacing the source."""
        bot.config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding", sliding_timeline_limit=29)
        bot.config.agents["general"].rooms = ["outside"]
        state = MatrixState.load(runtime_paths=bot.runtime_paths)
        state.add_room("outside", "!outside:example.org", "#outside:example.org", "Outside")
        save_matrix_state(state, bot.runtime_paths)
        bot.rooms = ["!old:example.org"]
        bot.running = True
        orchestrator = bot.orchestrator
        client = nio.AsyncClient("https://example.org", bot.agent_user.user_id, device_id="DEVICE")
        client.restore_login(bot.agent_user.user_id, "DEVICE", "token")
        session = open_durable_sync(
            client,
            consumer_id=uuid4(),
            store_path=tmp_path / "runtime-sliding",
            config=DurableSyncConfig(sliding=SlidingSyncConfig(room_subscriptions={"!old:example.org": {}})),
        )
        bot._ingestion_session = session
        monkeypatch.setattr(bot._room_lifecycle, "join_configured_rooms", AsyncMock(return_value=(set(), set())))
        monkeypatch.setattr(bot._room_lifecycle, "leave_unconfigured_rooms", AsyncMock(return_value=set()))
        for method in ("ensure_rooms_exist", "link_root_space", "_ensure_room_invitations"):
            monkeypatch.setattr(orchestrator._rooms, method, AsyncMock(return_value={}))
        monkeypatch.setattr(orchestrator, "refresh_agent_reply_memberships", AsyncMock())
        plan = ConfigUpdatePlan(
            new_config=bot.config,
            restart=set(),
            start=set(),
            remove=set(),
            mindroom_user_changed=False,
            room_access_changed=False,
            matrix_space_changed=False,
            authorization_changed=False,
            reconcile_rooms={"general"},
        )
        try:
            await orchestrator._reconcile_post_update_rooms(plan, changed_entities=set())
            assert bot._ingestion_session is session
            assert bot.rooms == ["!outside:example.org"]
            assert session._sliding is not None
            subscriptions = json.loads(session._sliding.request(0)[2])["room_subscriptions"]
            assert set(subscriptions) == {"!outside:example.org"}
            assert subscriptions["!outside:example.org"]["timeline_limit"] == 29
        finally:
            await session.close()
            await client.close()
            bot._ingestion_session = None
