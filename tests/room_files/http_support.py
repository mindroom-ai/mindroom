"""HTTP fixtures for room-file tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mindroom.api import main, room_files
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.constants import resolve_runtime_paths
from tests.room_files.support import ALICE, BOB, BOT, OTHER_ROOM, ROOM, plaintext

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.constants import RuntimePaths

BASE = f"/api/rooms/{ROOM}/files"


@dataclass
class _Matrix:
    state: object = field(default_factory=plaintext)
    members: dict[str, str | None] = field(default_factory=lambda: {ALICE: "Alice", BOB: "Bob"})
    state_reads: int = 0
    member_reads: int = 0

    async def room_get_state(self, room_id: str) -> object:
        self.state_reads += 1
        return self.state if room_id == ROOM else plaintext(room_id)

    async def joined(self, room_id: str) -> Mapping[str, str | None]:
        self.member_reads += 1
        return dict(self.members) if room_id == ROOM else {ALICE: "Alice"}


@dataclass
class Web:
    """Room-file test app, its controllable Matrix state, and a session client."""

    app: FastAPI
    paths: RuntimePaths
    matrix: _Matrix
    client: TestClient

    def headers(self, user: str = ALICE) -> dict[str, str]:
        """Create a live session for a test actor."""
        session = client_session_store(self.app).create(user)
        return {"Authorization": f"Bearer {session.token}"}

    def create(self, content: str = "some text", **fields: object) -> dict:
        """Create a file through the inline route and return its metadata."""
        response = self.client.post(
            f"{BASE}/entries",
            headers=self.headers(),
            json={"name": "test.txt", "content": content, **fields},
        )
        assert response.status_code == 201, response.text
        return response.json()

    def ticket(self, entry_id: str, **body: object) -> str:
        """Issue a download ticket and verify the response is not cacheable."""
        response = self.client.post(
            f"{BASE}/entries/{entry_id}/raw-ticket",
            headers=self.headers(),
            json=body or None,
        )
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        assert isinstance(response.json()["expires_at"], int)
        return response.json()["ticket"]


@pytest.fixture
def web(tmp_path: Path) -> Web:
    """Serve the production router and session/membership guards with live controllable Matrix responses."""
    app = FastAPI()
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    main.initialize_api_app(app, paths)
    app.include_router(room_files.router)
    matrix = _Matrix()
    state = ensure_app_state(app)
    state.room_members = matrix.joined
    state.room_state = AsyncMock(side_effect=AssertionError("Use raw Matrix room state, not the projection"))
    state.room_direct = AsyncMock(side_effect=AssertionError("Room files do not use direct-message status"))
    state.room_history = AsyncMock(side_effect=AssertionError("Room files do not use message history"))
    client = SimpleNamespace(
        user_id=BOT,
        rooms={room: nio.MatrixRoom(room, BOT) for room in (ROOM, OTHER_ROOM)},
        room_get_state=matrix.room_get_state,
    )
    state.room_bots = {"test": SimpleNamespace(running=True, client=client)}
    return Web(app, paths, matrix, TestClient(app))
