"""Shared audit API fixture for both client transports."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from fastapi import FastAPI

from mindroom.agent_activity.store import ActivityStore
from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app, install_client_api_routes
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.matrix.history_visibility import RoomHistory
from tests.agent_activity.helpers import ALIAS, ALICE, BOB, NONMEMBER, ORIGIN, OTHER, ROOM, AuditAPI
from tests.api.conftest import publish_api_config
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot

_PRIVATE_AGENT = {"display_name": "Private", "private": {"per": "user"}}


@pytest.fixture
def audit(tmp_path: Path) -> AuditAPI:
    """Bind the real router and client auth to independent test runtime state."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{ORIGIN}"]',
        },
    )
    https_app = FastAPI()
    main.initialize_api_app(https_app, paths)
    https_app.add_middleware(main._RuntimeDashboardCorsMiddleware, api_app=https_app)
    install_client_api_routes(https_app, include_websockets=True)
    config = Config.model_validate(
        {
            "agents": {
                "helper": {"display_name": "Helper"},
                "planner": {"display_name": "Planner"},
                "personal": {"display_name": "Personal"},
                "private_helper": _PRIVATE_AGENT,
            },
            "teams": {"team": {"display_name": "Team", "role": "Test", "agents": ["personal"]}},
            "authorization": {"aliases": {ALICE: [ALIAS]}},
        },
    )
    config.record_generated_agents(
        {"personal": GeneratedAgentInfo(created=False, allowed_tools=(), owners=(ALICE,))},
        added_agents_section=False,
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(https_app, config)
    store = ActivityStore(paths.storage_root / "tracking" / "agent_activity.sqlite")
    store.initialize()
    bind_test_embedded_runtime(https_app, activity_store=store)
    api = AuditAPI(
        paths,
        store,
        config,
        https_app,
        create_client_api_app(https_app),
        {ROOM: {ALICE, ALIAS, BOB}, OTHER: {ALICE, BOB}, NONMEMBER: {BOB}},
        {},
        [],
    )

    async def room_members(room_id: str) -> dict[str, str | None]:
        api.probes.append(room_id)
        return dict.fromkeys(api.member_rooms.get(room_id, ()))

    async def room_history(room_id: str, user_id: str) -> RoomHistory | None:
        assert user_id in api.member_rooms[room_id]
        answer = api.history.get(room_id, RoomHistory("shared", 0, 0))
        if isinstance(answer, Exception):
            raise answer
        return answer

    state = app_state(https_app)
    state.room_bots = {
        "helper": cast(
            "AgentBot",
            SimpleNamespace(
                running=True,
                client=SimpleNamespace(rooms=dict.fromkeys(api.member_rooms)),
            ),
        ),
    }
    state.room_members_for_listing = room_members
    state.room_history = room_history
    return api
