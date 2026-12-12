"""Small fixtures for testing the reader independently of runtime producers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.models import ActivityRecord, AgentActionDetail, now_ms
from mindroom.config.main import Config
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from fastapi import FastAPI
    from httpx import Response

    from mindroom.agent_activity.models import AgentScope
    from mindroom.agent_activity.store import ActivityStore
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.history_visibility import RoomHistory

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
    updated: int | None = None,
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
    return ActivityRecord(
        AgentActionDetail.model_validate(defaults | fields),
        stamp,
        updated or stamp,
        scope,
        personal_agents,
    )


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


def activity_config() -> Config:
    """Build the shared config used to exercise the primary recording boundaries."""
    return Config.model_validate({"agents": {"helper": {"display_name": "Helper"}}, "memory": {"backend": "none"}})
