"""Small fixtures for testing the reader independently of runtime producers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.models import ActivityRecord, AgentActionDetail, now_ms
from mindroom.agent_activity.recorder import AgentActivityRecorder
from mindroom.api.client_sessions import client_session_store
from mindroom.config.main import Config
from mindroom.message_target import MessageTarget
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_relation_lookup
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import nio
    from fastapi import FastAPI
    from httpx import Response

    from mindroom.agent_activity.models import AgentScope
    from mindroom.agent_activity.store import ActivityStore
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.history_visibility import RoomHistory
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

ALICE = "@alice:localhost"
BOB = "@bob:localhost"
ALIAS = "@bridge_alice:localhost"
ROOM = "!room:localhost"
API_PATH = "/api/audit/agent-actions"
ORIGIN = "https://chat.example.org"
OTHER = "!other:localhost"
NONMEMBER = "!nonmember:localhost"
UNKNOWN = "!unseen:localhost"


def action(
    key: str,
    *,
    timestamp: int | None = None,
    scope: AgentScope = "shared",
    personal_agents: tuple[str, ...] = (),
    **fields: object,
) -> ActivityRecord:
    """Build one already-sanitized fixture record, overriding any public fields."""
    stamp = now_ms() if timestamp is None else timestamp
    defaults = {
        "action_id": action_id("tool", key),
        "timestamp": ActivityRecord.timestamp_at(stamp),
        "agent_name": "helper",
        "requester_user_id": ALICE,
        "room_id": ROOM,
        "thread_id": None,
        "event_id": None,
        "category": "tool_call",
        "tool_name": "read_notes",
        "status": "completed",
        "summary": "Read notes",
        "redacted_args_preview": None,
        "redacted_result_preview": None,
        "redacted_error_preview": None,
        "duration_ms": None,
        "source_kind": "tool",
        "metadata": {},
    }
    return ActivityRecord(AgentActionDetail.model_validate(defaults | fields), stamp, stamp, scope, personal_agents)


@dataclass
class AuditAPI:
    """A request surface with observable live Matrix room readers."""

    paths: RuntimePaths
    store: ActivityStore
    config: Config
    https_app: FastAPI
    olm_app: FastAPI
    member_rooms: dict[str, set[str]]
    history: dict[str, RoomHistory | Exception | None]
    probes: list[str]

    def get(self, suffix: str = "", *, user: str | None = ALICE, **params: str | int) -> Response:
        """Send an Olm-carried audit request through the authenticated client app."""
        identity = None if user is None else matrix_identity(user)
        return matrix_http_client(self.olm_app, identity).get(API_PATH + suffix, params=params)

    def http(self, *, base_url: str = "https://example.org") -> AsyncClient:
        """Use HTTPS client-session auth on the test's current loop, shared with the live journal."""
        token = client_session_store(self.https_app).create(ALICE).token
        return AsyncClient(
            transport=ASGITransport(app=self.https_app),
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
        )


@asynccontextmanager
async def recording(storage_root: Path) -> AsyncIterator[AgentActivityRecorder]:
    """Drain the test recorder even if an assertion fails while it is running."""
    recorder = AgentActivityRecorder(storage_root)
    await recorder.start()
    try:
        yield recorder
    finally:
        await recorder.stop()


def activity_tool_context(
    config: Config,
    paths: RuntimePaths,
    *,
    client: nio.AsyncClient | None = None,
    target: MessageTarget | None = None,
) -> ToolRuntimeContext:
    """Build an isolated tool runtime attributed to the helper's test turn."""
    return make_test_tool_runtime_context(
        agent_name="helper",
        target=target if target is not None else MessageTarget(ROOM, None, None, "$request", "session"),
        requester_id=ALICE,
        client=AsyncMock() if client is None else client,
        config=config,
        runtime_paths=paths,
        conversation_reader=AsyncMock(),
        relations=make_relation_lookup(),
    )


def activity_config() -> Config:
    """Build the shared config used to exercise the primary recording boundaries."""
    return Config.model_validate({"agents": {"helper": {"display_name": "Helper"}}, "memory": {"backend": "none"}})
