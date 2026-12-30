"""Client authentication and visibility rules for indexed activity."""

from __future__ import annotations

from unittest.mock import AsyncMock, call

import nio
import pytest
from fastapi.testclient import TestClient

from mindroom.agent_activity.models import RETENTION_MS, now_ms
from mindroom.agent_activity.visibility import RoomVisibility
from mindroom.api.app_state import app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import current_entity_id
from mindroom.matrix.history_visibility import RoomHistory, read_room_history
from mindroom.personal_agents import _write_personal_agent_roster
from tests.agent_activity.helpers import ALIAS, ALICE, API_PATH, BOB, NONMEMBER, ORIGIN, ROOM, UNKNOWN, AuditAPI, action
from tests.support.matrix_http import matrix_http_client


def test_both_transports_admit_only_client_sessions_and_never_cache(audit: AuditAPI) -> None:
    """Browser origins and server-verified Matrix identities both use the two-route client API."""
    record = action("visible")
    audit.store.write([record])
    https = TestClient(audit.https_app, base_url="https://mindroom.example.org")
    headers = {
        "Origin": ORIGIN,
        "Authorization": f"Bearer {client_session_store(audit.https_app).create(ALICE).token}",
    }
    for suffix in ("", f"/{record.detail.action_id}"):
        direct = https.get(API_PATH + suffix, headers=headers)
        matrix = audit.get(suffix)
        assert direct.status_code == matrix.status_code == 200
        assert direct.headers["access-control-allow-origin"] == ORIGIN
        assert direct.headers["cache-control"] == matrix.headers["cache-control"] == "no-store"
        assert direct.json() == matrix.json()
        unauthorized = audit.get(suffix, user=None)
        assert unauthorized.status_code == 401
        assert unauthorized.headers["cache-control"] == "no-store"
        assert audit.get(suffix, user=current_entity_id(ROUTER_AGENT_NAME, audit.paths).full_id).status_code == 403
    preflight = https.options(
        API_PATH,
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == ORIGIN
    assert audit.get("/missing").headers["cache-control"] == "no-store"
    assert matrix_http_client(audit.olm_app, ALICE).get(API_PATH).status_code == 401


def test_membership_history_and_missing_details_fail_closed(audit: AuditAPI) -> None:
    """Only live joined rooms with a readable history window contribute actions."""
    current = now_ms() - 100
    old = action("old", timestamp=current - 2500)
    fresh = action("fresh", timestamp=current)
    nonmember = action("nonmember", room_id=NONMEMBER)
    no_bot = action("no-bot", room_id=UNKNOWN)
    no_room = action("no-room", room_id=None)
    empty_room = action("empty-room", room_id="")
    expired = action("expired", timestamp=current - RETENTION_MS - 1)
    audit.store.write([old, fresh, nonmember, no_bot, no_room, empty_room, expired])
    audit.history[ROOM] = RoomHistory("joined", current - 2000, current - 3000)
    assert [item["action_id"] for item in audit.get().json()["items"]] == [fresh.detail.action_id]
    assert UNKNOWN not in audit.probes
    assert (
        audit.get(room_id=NONMEMBER).json()
        == audit.get(room_id="!made-up:localhost").json()
        == {
            "items": [],
            "next_cursor": None,
            "has_more": False,
        }
    )
    missing = audit.get("/missing")
    assert missing.status_code == 404
    for record in (old, nonmember, no_bot, no_room, empty_room, expired):
        detail = audit.get(f"/{record.detail.action_id}")
        assert detail.status_code == 404
        assert detail.json() == missing.json()
    assert audit.get(f"/{fresh.detail.action_id}").status_code == 200
    for unavailable in (ValueError("history unavailable"), None):
        audit.history[ROOM] = unavailable
        assert not audit.get().json()["items"]
        assert audit.get(f"/{fresh.detail.action_id}").status_code == 404
    state = app_state(audit.https_app)
    state.room_history = None
    assert not audit.get().json()["items"]
    state.room_members_for_listing = None
    for resp in (audit.get(), audit.get(room_id=NONMEMBER), audit.get(f"/{fresh.detail.action_id}")):
        assert resp.status_code == 503


@pytest.mark.asyncio
async def test_cached_rooms_do_not_repeat_empty_membership_checks() -> None:
    """Repeated row batches from an already-checked room need no membership callback."""
    joined = AsyncMock(side_effect=[[], [ROOM]])
    rooms = RoomVisibility(ALICE, frozenset({ROOM}), joined, AsyncMock(return_value=RoomHistory("shared", 0, 0)))
    await rooms.verify(())
    await rooms.verify(())
    for _ in range(3):
        await rooms.verify((ROOM,))
    assert rooms.allows(ROOM, now_ms())
    assert joined.await_args_list == [call(()), call([ROOM])]


@pytest.mark.asyncio
async def test_policy_relaxation_does_not_reveal_actions_at_or_before_the_change(audit: AuditAPI) -> None:
    """A viewer who joined after the switch to shared history sees only actions after the policy event."""
    change = now_ms() - 2000
    client = AsyncMock()
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": change,
                "content": {"history_visibility": "shared"},
            },
            {
                "type": "m.room.member",
                "state_key": ALICE,
                "origin_server_ts": change + 1000,
                "content": {"membership": "join"},
            },
        ],
        ROOM,
    )
    audit.history[ROOM] = await read_room_history(client, ROOM, ALICE)
    old, tie, new = [action(str(stamp), timestamp=stamp) for stamp in (change - 1, change, change + 1)]
    audit.store.write([old, tie, new])
    for params in ({}, {"room_id": ROOM}):
        assert [item["action_id"] for item in audit.get(**params).json()["items"]] == [new.detail.action_id]
    for row in (old, tie):
        assert audit.get(f"/{row.detail.action_id}").status_code == 404
    assert audit.get(f"/{new.detail.action_id}").status_code == 200


def test_live_owner_and_private_scope_prefilters_hide_rows_before_membership_probes(audit: AuditAPI) -> None:
    """Generated agents, their teams, and private instances cannot be enumerated by room peers."""
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="personal_template",
                user_id=ALICE,
                username="alice",
                agent_name="personal",
                matrix_username=None,
                user_display_name="Alice",
                source_room_id=ROOM,
            ),
        ],
    )
    _write_personal_agent_roster(audit.paths, roster)
    private = action("private", scope="private", agent_name="private_helper")
    private_before_scope_was_enabled = action("formerly-shared", agent_name="private_helper")
    personal = action("personal", scope="personal", agent_name="personal", personal_agents=("personal",))
    team = action("team", scope="personal", agent_name="team", personal_agents=("personal",))
    current_team_only = action("team-policy-now", agent_name="team")
    old_deleted = action("deleted", scope="personal", agent_name="deleted")
    owner_rows = [private, private_before_scope_was_enabled, personal, team, current_team_only]
    audit.store.write([*owner_rows, old_deleted])
    assert not audit.get(user=BOB).json()["items"]
    assert audit.probes == []
    for record in owner_rows:
        assert audit.get(f"/{record.detail.action_id}", user=BOB).status_code == 404
    assert audit.probes == []
    assert {item["action_id"] for item in audit.get(user=ALIAS).json()["items"]} == {
        row.detail.action_id for row in owner_rows
    }
    # Revoke the live roster without publishing a new config.
    _write_personal_agent_roster(audit.paths, PersonalAgentRoster())
    assert {item["agent_name"] for item in audit.get().json()["items"]} == {"private_helper"}
    # Even if an administrator reuses the name with a shared definition, a recorded personal action stays hidden.
    audit.config.record_generated_agents({}, added_agents_section=False)
    for record in (personal, team, old_deleted):
        assert audit.get(f"/{record.detail.action_id}").status_code == 404
    audit.config.agents["private_helper"] = audit.config.agents["helper"]
    assert audit.get(f"/{private.detail.action_id}", user=BOB).status_code == 404
