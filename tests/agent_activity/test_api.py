"""The same read policy applies to both client transports, to pagination, and to detail."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from mindroom.agent_activity.models import RETENTION_MS, ActivityRecord, now_ms
from mindroom.agent_activity.recorder import ActivityContext, AgentActivityRecorder, record_activity
from mindroom.agent_activity.store import ActivityStore
from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import client_session_store
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.entity_resolution import current_entity_id, persist_offline_entity_accounts
from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix.history_visibility import RoomHistory
from mindroom.personal_agents import _write_personal_agent_roster
from mindroom.tool_system.events import tool_args_chat_preview
from tests.agent_activity.helpers import ALIAS, ALICE, BOB, ROOM, action
from tests.api.conftest import publish_api_config
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fastapi import FastAPI
    from httpx import Response

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths

_PATH = "/api/audit/agent-actions"
_ORIGIN = "https://chat.example.org"
_OTHER = "!other:localhost"
_NONMEMBER = "!nonmember:localhost"
_UNKNOWN = "!unseen:localhost"
_PRIVATE_AGENT = {"display_name": "Private", "private": {"per": "user"}}


@dataclass
class AuditAPI:
    """A request surface with observable live Matrix room readers."""

    paths: RuntimePaths
    store: ActivityStore
    config: Config
    olm_app: FastAPI
    member_rooms: dict[str, set[str]]
    history: dict[str, RoomHistory | Exception | None]
    probes: list[str]

    def get(self, suffix: str = "", *, user: str | None = ALICE, **params: str | int) -> Response:
        """Send an Olm-carried audit request through the authenticated client app."""
        identity = None if user is None else matrix_identity(user)
        return matrix_http_client(self.olm_app, identity).get(_PATH + suffix, params=params)


@pytest.fixture
def audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AuditAPI:
    """Bind the real router and client auth to independent test runtime state."""
    monkeypatch.setattr(main.app.state, "mindroom_app_state", None, raising=False)
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]',
        },
    )
    main.initialize_api_app(main.app, paths)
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
    publish_api_config(main.app, config)
    store = ActivityStore(paths.storage_root / "tracking" / "agent_activity.sqlite")
    store.initialize()
    bind_test_embedded_runtime(main.app, activity_store=store)
    api = AuditAPI(
        paths,
        store,
        config,
        create_client_api_app(main.app),
        {ROOM: {ALICE, ALIAS, BOB}, _OTHER: {ALICE, BOB}, _NONMEMBER: {BOB}},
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

    state = app_state(main.app)
    state.room_bots = {
        "helper": cast(
            "AgentBot",
            SimpleNamespace(
                running=True,
                client=SimpleNamespace(rooms=dict.fromkeys(api.member_rooms)),
            ),
        ),
    }
    state.room_members = room_members
    state.room_history = room_history
    return api


def test_both_transports_admit_only_client_sessions_and_never_cache(audit: AuditAPI) -> None:
    """Browser origins and server-verified Matrix identities both use the two-route client API."""
    record = action("visible")
    audit.store.write([record])
    https = TestClient(main.app, base_url="https://mindroom.example.org")
    headers = {"Origin": _ORIGIN, "Authorization": f"Bearer {client_session_store(main.app).create(ALICE).token}"}
    for suffix in ("", f"/{record.detail.action_id}"):
        direct = https.get(_PATH + suffix, headers=headers)
        matrix = audit.get(suffix)
        assert direct.status_code == matrix.status_code == 200
        assert direct.headers["access-control-allow-origin"] == _ORIGIN
        assert direct.headers["cache-control"] == matrix.headers["cache-control"] == "no-store"
        assert direct.json() == matrix.json()
        unauthorized = audit.get(suffix, user=None)
        assert unauthorized.status_code == 401
        assert unauthorized.headers["cache-control"] == "no-store"
        assert audit.get(suffix, user=current_entity_id(ROUTER_AGENT_NAME, audit.paths).full_id).status_code == 403
    preflight = https.options(
        _PATH,
        headers={
            "Origin": _ORIGIN,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == _ORIGIN
    assert audit.get("/missing").headers["cache-control"] == "no-store"
    assert matrix_http_client(audit.olm_app, ALICE).get(_PATH).status_code == 401


def test_list_filters_search_visible_columns_and_treats_wildcards_as_literals(audit: AuditAPI) -> None:
    """Filters compose across rooms; results and errors cannot be searched through the list."""
    clock = now_ms() - 10_000
    first = action(
        "with-wildcards",
        timestamp=clock,
        redacted_args_preview=r"path=C:\notes_100%",
        summary="Exported notes",
    )
    second = action(
        "write",
        room_id=_OTHER,
        agent_name="planner",
        timestamp=clock + 500,
        category="external_write",
        status="failed",
        redacted_error_preview="detail-error-only",
        redacted_result_preview="detail-result-only",
        summary="Exported report",
    )
    third = action("without-wildcards", timestamp=clock + 1000, redacted_args_preview="path=C:notesA100X")
    audit.store.write([first, second, third])

    def ids(**params: str | int) -> list[str]:
        response = audit.get(**params)
        assert response.status_code == 200
        assert all(
            "redacted_result_preview" not in item and "metadata" not in item for item in response.json()["items"]
        )
        return [item["action_id"] for item in response.json()["items"]]

    first_id, second_id, third_id = (row.detail.action_id for row in (first, second, third))
    assert ids() == [third_id, second_id, first_id]
    assert ids(room_id=ROOM) == [third_id, first_id]
    assert ids(agent_name="planner") == [second_id]
    assert ids(category="external_write", status="failed", q="EXPORTED") == [second_id]
    assert ids(since=ActivityRecord.timestamp_at(clock + 1).isoformat(), until=second.detail.timestamp.isoformat()) == [
        second_id,
    ]
    assert ids(q="read_notes") == [third_id, second_id, first_id]
    assert ids(q="detail-result-only") == ids(q="detail-error-only") == []
    for q in ("%", "_100%", "\\", r"C:\notes_100%"):
        assert ids(q=q) == [first_id]
    assert ids(limit=0) == [third_id]
    assert audit.get(q="x" * 129).status_code == 422
    assert (
        audit.get(since=third.detail.timestamp.isoformat(), until=first.detail.timestamp.isoformat()).status_code == 422
    )


def test_cursor_orders_timestamp_ties_and_has_more_counts_only_authorized_rows(audit: AuditAPI) -> None:
    """Scan past a SQL chunk of unauthorized rows; those rows cannot create a continuation."""
    stamp = now_ms() - 2000
    visible = [action(f"visible{i}", timestamp=stamp) for i in range(3)]
    hidden = [action(f"hidden{i}", timestamp=stamp + 1000, room_id=_NONMEMBER) for i in range(135)]
    hidden += [action("last-hidden", timestamp=stamp - 1, room_id=_NONMEMBER)]
    audit.store.write([*visible, *hidden])
    expected = sorted((record.detail.action_id for record in visible), reverse=True)
    assert audit.get(limit=999).json()["has_more"] is False
    first = audit.get(limit=1).json()
    cursor = first["next_cursor"]
    assert first["has_more"] is True
    assert [item["action_id"] for item in first["items"]] == expected[:1]
    rest = audit.get(limit=2, cursor=cursor).json()
    assert rest["has_more"] is False
    assert rest["next_cursor"] is None
    assert [item["action_id"] for item in rest["items"]] == expected[1:]
    for params in (
        {"cursor": "%!"},
        {"cursor": "YWJj"},
        {"cursor": cursor, "room_id": ROOM},
        {"cursor": cursor, "q": "read"},
    ):
        assert audit.get(**params).status_code == 400


def test_membership_history_and_missing_details_fail_closed(audit: AuditAPI) -> None:
    """Only live joined rooms with a readable history window contribute actions."""
    current = now_ms() - 100
    old = action("old", timestamp=current - 2500)
    fresh = action("fresh", timestamp=current)
    nonmember = action("nonmember", room_id=_NONMEMBER)
    no_bot = action("no-bot", room_id=_UNKNOWN)
    no_room = action("no-room", room_id=None)
    empty_room = action("empty-room", room_id="")
    expired = action("expired", timestamp=current - RETENTION_MS - 1)
    audit.store.write([old, fresh, nonmember, no_bot, no_room, empty_room, expired])
    audit.history[ROOM] = RoomHistory("joined", current - 2000, current - 3000)
    assert [item["action_id"] for item in audit.get().json()["items"]] == [fresh.detail.action_id]
    assert _UNKNOWN not in audit.probes
    assert (
        audit.get(room_id=_NONMEMBER).json()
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
    state = app_state(main.app)
    state.room_history = None
    assert not audit.get().json()["items"]
    state.room_members = None
    for resp in (audit.get(), audit.get(room_id=_NONMEMBER), audit.get(f"/{fresh.detail.action_id}")):
        assert resp.status_code == 503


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


@pytest.mark.asyncio
async def test_journal_redaction_masks_event_and_thread_without_a_search_oracle(
    audit: AuditAPI,
    tmp_path: Path,
) -> None:
    """Use the actual journal redaction table through its batch reader, never direct SQLite from the API."""
    now = now_ms()
    visible = action(
        "safe",
        timestamp=now - 1000,
        summary="public text",
        event_id="$public",
        redacted_result_preview="ok",
    )
    by_event = action(
        "redact-by-event",
        timestamp=now,
        event_id="$removed",
        summary="withheld sentence",
        redacted_args_preview="sensitive text",
        redacted_result_preview="result",
        redacted_error_preview="error",
    )
    by_thread = action("redact-by-thread", timestamp=now, thread_id="$thread", summary="withheld sentence")
    await asyncio.to_thread(audit.store.write, [visible, by_event, by_thread])
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite")
    calls: list[set[tuple[str, str]]] = []

    async def redactions(refs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        calls.append(set(refs))
        return await journal.redacted_event_ids(refs)

    try:
        for event in ("$removed", "$thread"):
            await journal.backend.write(
                lambda tx, event=event: tx.execute(
                    "INSERT INTO event_redactions (agent_name, room_id, event_id) VALUES (?, ?, ?)",
                    ("planner", ROOM, event),
                ),
            )
        await journal.backend.write(
            lambda tx: tx.execute(
                "INSERT INTO event_redactions (agent_name, room_id, event_id) VALUES (?, ?, ?)",
                ("helper", _OTHER, "$public"),
            ),
        )
        state = app_state(main.app)
        assert state.embedded is not None
        state.embedded = replace(state.embedded, redacted_event_ids=redactions)
        headers = {"Authorization": f"Bearer {client_session_store(main.app).create(ALICE).token}"}
        async with AsyncClient(
            transport=ASGITransport(app=main.app),
            base_url="https://mindroom.example.org",
            headers=headers,
        ) as client:
            page = (await client.get(_PATH)).json()
            assert calls == [{(ROOM, "$removed"), (ROOM, "$thread"), (ROOM, "$public")}]
            assert [item["summary"] for item in page["items"]] == ["[redacted]", "[redacted]", "public text"]
            detail = (await client.get(f"{_PATH}/{by_event.detail.action_id}")).json()
            assert detail["summary"] == "[redacted]"
            assert all(
                detail[field] is None
                for field in ("redacted_args_preview", "redacted_result_preview", "redacted_error_preview")
            )
            for q in ("withheld", "sensitive text"):
                assert (await client.get(_PATH, params={"q": q})).json() == {
                    "items": [],
                    "has_more": False,
                    "next_cursor": None,
                }
            assert len((await client.get(_PATH, params={"q": "helper"})).json()["items"]) == 3
            searched = (await client.get(_PATH, params={"q": "text", "limit": 1})).json()
            assert [item["action_id"] for item in searched["items"]] == [visible.detail.action_id]
            assert searched["has_more"] is False
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_search_cannot_detect_a_credential_in_a_recorded_tool_call(audit: AuditAPI) -> None:
    """Exercise the same input-to-preview boundary as tool execution, then search through the public API."""
    recorder = AgentActivityRecorder(audit.paths.storage_root)
    await recorder.start()
    try:
        record_activity(
            audit.config,
            audit.paths,
            ActivityContext("helper", ALICE, ROOM),
            "tool",
            ("privacy",),
            "completed",
            "Tool call completed",
            arguments={"api_key": "fixture-credential", "file": "agenda.txt"},
            render_arguments=tool_args_chat_preview,
        )
    finally:
        await recorder.stop()
    assert len(audit.get(q="agenda.txt").json()["items"]) == 1
    assert audit.get(q="fixture-credential").json() == {"items": [], "next_cursor": None, "has_more": False}
