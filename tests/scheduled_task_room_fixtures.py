"""Shared fixtures for room-backed scheduling integration tests."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

import nio
import pytest_asyncio
from nio.durable import (
    DurableSync,
    DurableSyncConfig,
    SlidingSyncConfig,
    open_durable_sync,
)

from mindroom.config.main import Config
from mindroom.matrix.users import AgentMatrixUser
from mindroom.scheduling.tasks import ScheduledWorkflow
from tests.bot_helpers import make_test_agent_bot
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    scheduled_task_state_event,
)
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.bot import AgentBot


def bind_schedule_runtime(config: Config, tmp_path: Path) -> Config:
    """Bind this config to an isolated runtime."""
    return bind_runtime_paths(config, orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def make_schedule_bot(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
    *,
    user_id: str | None = None,
) -> AgentBot:
    """Build a bot with real journal and schedule owners."""
    user = AgentMatrixUser(
        agent_name=agent_name,
        user_id=user_id or f"@{agent_name}:mindroom.com",
        password="test",  # noqa: S106
        display_name=agent_name,
    )
    bot = make_test_agent_bot(
        agent_user=user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["lobby"],
    )
    bot.client = make_matrix_client_mock(user_id=user.user_id)
    bot.client.rooms = {room_id: nio.MatrixRoom(room_id, user.user_id) for room_id in joined_room_ids}
    install_runtime_journal_support(bot)
    return bot


@pytest_asyncio.fixture
async def native_bot(tmp_path: Path) -> AsyncIterator[AgentBot]:
    """A running schedule owner with a real ephemeral runtime and fake Matrix transport."""
    config = bind_schedule_runtime(Config(agents={"general": {"display_name": "General"}}), tmp_path)
    user_id = entity_ids(config, runtime_paths_for(config))["general"].full_id
    bot = make_schedule_bot("general", config, (), user_id=user_id)
    bot.rooms = []
    bot.running = True
    bot._first_sync_done = True
    assert bot.client is not None
    async with managed_schedule_bot(bot):
        yield bot


@asynccontextmanager
async def managed_schedule_bot(bot: AgentBot) -> AsyncIterator[None]:
    """Close the resources opened by a test schedule owner, even after a failed assertion."""
    runtime = bot.orchestrator
    try:
        yield
    finally:
        await runtime.scheduled_tasks.stop()
        await runtime._workflow_runtime.close_store()
        if runtime._open_journal is not None:
            await runtime._open_journal.close()


@asynccontextmanager
async def owned_schedule_source(bot: AgentBot, store_path: Path) -> AsyncIterator[DurableSync]:
    """Open and bind one persistent nio ingestion source for this test bot."""
    principal = bot.journal_principal()
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    client = nio.AsyncClient("https://localhost", bot.agent_user.user_id, device_id="DEVICE")
    client.restore_login(bot.agent_user.user_id, "DEVICE", "token")
    sliding = (
        SlidingSyncConfig(lists={"mindroom": {"ranges": [[0, 99]]}})
        if bot.config.matrix_sync.mode == "sliding"
        else None
    )
    session = open_durable_sync(
        client,
        consumer_id=consumer.generation,
        store_path=store_path,
        config=DurableSyncConfig(sliding=sliding),
    )
    bot.client, bot._ingestion_session = client, session
    skip_crypto_maintenance(session)
    try:
        await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=session.stream_id)
        yield session
    finally:
        await session.close()
        await client.close()


@asynccontextmanager
async def running_schedule_sync(bot: AgentBot) -> AsyncIterator[None]:
    """Drive real admission until the test's wire and runner assertions are complete."""
    sync = asyncio.create_task(bot.sync_forever())
    try:
        yield
    finally:
        sync.cancel()
        await asyncio.gather(sync, return_exceptions=True)
        await bot.orchestrator.scheduled_tasks.stop()


def joined_member(*, direct: bool = False) -> dict[str, object]:
    """Represent the reminder creator as an active Matrix room member."""
    return {
        "type": "m.room.member",
        "state_key": "@alice:localhost",
        "sender": "@alice:localhost",
        "event_id": "$alice_joined",
        "origin_server_ts": 1,
        "content": {"membership": "join", "is_direct": direct},
    }


def native_reminder(room_id: str, owner: str, **workflow_updates: object) -> dict[str, Any]:
    """Build a pending, bot-authored native reminder slot."""
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="Water the plants",
        description="Plants",
        room_id=room_id,
        created_by="@alice:localhost",
    ).model_copy(update=workflow_updates)
    return scheduled_task_state_event(
        NATIVE_SLOT_ID,
        {
            "task_id": NATIVE_SLOT_ID,
            "owner": owner,
            "revision": "rev",
            "status": "pending",
            "workflow": workflow.model_dump_json(),
        },
        room_id=room_id,
        sender=owner,
    )
