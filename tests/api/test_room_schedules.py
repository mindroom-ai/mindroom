"""The room schedule status endpoint presents only the local telemetry of the requested joined room."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from mindroom.api.app_state import ensure_app_state
from mindroom.api.main import app as main_app
from mindroom.api.room_schedules import router
from mindroom.config.main import Config
from mindroom.scheduling.run_telemetry import get_schedule_telemetry, record_schedule_outcome, set_schedule_next_run
from tests.access_schema_support import joined_members_response
from tests.api.test_plugin_room_readers import _bound, _client
from tests.conftest import test_runtime_paths
from tests.test_plugin_routes import _api_state, _signed_in

if TYPE_CHECKING:
    from pathlib import Path


def test_schedule_status_requires_live_membership_and_projects_utc_milliseconds(tmp_path: Path) -> None:
    """Joined readers see room outcomes and timestamps, but never stored failure diagnostics."""
    rooms = "!haven:localhost", "!empty:localhost", "!private:localhost"
    room, empty, private = rooms
    url = f"/api/rooms/{room}/schedules/status"
    assert TestClient(main_app).get(url).status_code == 401

    alice = "@alice:localhost"
    client = _client(joined_rooms=rooms)
    client.joined_members.side_effect = lambda rid: joined_members_response(
        rid,
        client.user_id,
        *(() if rid == private else (alice,)),
    )
    app = _bound(client)
    app.include_router(router)
    paths = test_runtime_paths(tmp_path)
    ensure_app_state(app).api_state = _api_state(Config(), paths)
    fired = datetime(1970, 1, 1, 0, 0, 1, 123_000, tzinfo=UTC)
    set_schedule_next_run(paths, room, "daily", fired + timedelta(days=1))
    record_schedule_outcome(
        paths,
        room,
        "daily",
        outcome="failed",
        source_event_id="$trigger",
        fired_at=fired,
        completed_at=fired + timedelta(seconds=1),
        error="pre-join diagnostic not for the feed",
    )
    run = get_schedule_telemetry(paths, room, "daily")
    assert run is not None
    assert run.last_error == "pre-join diagnostic not for the feed"
    record_schedule_outcome(paths, private, "hidden", outcome="failed", error="not for this reader")

    http = TestClient(app)
    auth = _signed_in(app, alice)
    assert http.get(f"/api/rooms/{private}/schedules/status", headers=auth).status_code == 403
    assert http.get(f"/api/rooms/{empty}/schedules/status", headers=auth).json() == {"tasks": {}}
    response = http.get(url, headers=auth)
    assert response.status_code == 200
    assert response.json() == {
        "tasks": {
            "daily": {
                "run_count": 1,
                "last_fired_at": 1_123,
                "last_completed_at": 2_123,
                "last_outcome": "failed",
                "last_error": None,
                "next_run_at": 86_401_123,
            },
        },
    }
