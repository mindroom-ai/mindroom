"""The same read policy applies to both client transports, to pagination, and to detail."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import nio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from mindroom.agent_activity.models import RETENTION_MS, ActivityRecord, now_ms
from mindroom.agent_activity.recorder import ActivityContext, AgentActivityRecorder, record_activity
from mindroom.agent_activity.store import ActivityStore
from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app, install_client_api_routes
from mindroom.api.client_sessions import client_session_store
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.custom_tools import matrix_api, matrix_message
from mindroom.custom_tools.github import GithubTools
from mindroom.custom_tools.google_calendar import GoogleCalendarTools
from mindroom.custom_tools.google_docs import GoogleDocsTools
from mindroom.custom_tools.google_drive import GoogleDriveTools
from mindroom.entity_resolution import current_entity_id, persist_offline_entity_accounts
from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.history_visibility import RoomHistory, read_room_history
from mindroom.message_target import MessageTarget
from mindroom.oauth.providers import OAuthConnectionRequired, oauth_connection_required_payload
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.personal_agents import _write_personal_agent_roster
from mindroom.tool_system.events import tool_args_chat_preview
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable, toolkit_function
from tests.agent_activity.helpers import ALIAS, ALICE, BOB, ROOM, action
from tests.api.conftest import publish_api_config
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.journal_helpers import record_room_history_recovery
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.runtime_fixture_helpers import make_relation_lookup
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from httpx import Response

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.invocation import CallResult
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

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
    https_app: FastAPI
    olm_app: FastAPI
    member_rooms: dict[str, set[str]]
    history: dict[str, RoomHistory | Exception | None]
    probes: list[str]

    def get(self, suffix: str = "", *, user: str | None = ALICE, **params: str | int) -> Response:
        """Send an Olm-carried audit request through the authenticated client app."""
        identity = None if user is None else matrix_identity(user)
        return matrix_http_client(self.olm_app, identity).get(_PATH + suffix, params=params)


@pytest.fixture
def audit(tmp_path: Path) -> AuditAPI:
    """Bind the real router and client auth to independent test runtime state."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]',
        },
    )
    https_app = FastAPI()
    main.initialize_api_app(https_app, paths)
    main._add_dashboard_cors_middleware(https_app, paths)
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
    state.room_members = room_members
    state.room_history = room_history
    return api


async def _run_audited_calls(
    audit: AuditAPI,
    *calls: tuple[ToolFunction, dict[str, object]],
    client: nio.AsyncClient | None = None,
) -> list[CallResult]:
    bind_test_embedded_runtime(
        audit.https_app,
        activity_store=audit.store,
        redacted_event_ids=AsyncMock(return_value=set()),
    )
    context = make_test_tool_runtime_context(
        agent_name="helper",
        target=MessageTarget(ROOM, None, None, "$request", "session"),
        requester_id=ALICE,
        client=AsyncMock() if client is None else client,
        config=audit.config,
        runtime_paths=audit.paths,
        conversation_reader=AsyncMock(),
        relations=make_relation_lookup(),
    )
    recorder = AgentActivityRecorder(audit.paths.storage_root)
    await recorder.start()
    try:
        with tool_runtime_context(context):
            return [
                await run_tool_call(
                    function,
                    arguments,
                    ToolCallContext(run_id="run", session_id="session", call_id=str(index), user_id=ALICE),
                    middleware=[build_tool_hook_middleware(context.hooks, audit.config, audit.paths)],
                )
                for index, (function, arguments) in enumerate(calls)
            ]
    finally:
        await recorder.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["exception", "mapping", "json", "tool_value"])
async def test_oauth_connection_prompt_is_not_persisted_or_returned_by_audit(audit: AuditAPI, form: str) -> None:
    """Even shared-agent rows can show only a fixed diagnostic, never the connection link."""
    marker = "fixture-link-marker"
    link = f"https://example.org/connect?example={marker}"

    async def connect_service() -> object:
        prompt = OAuthConnectionRequired(f"Open {link}", connect_url=link)
        if form == "exception":
            raise prompt
        payload = oauth_connection_required_payload(prompt)
        if form == "mapping":
            return payload
        encoded = json.dumps(payload)
        return ToolValue(content=encoded) if form == "tool_value" else encoded

    [result] = await _run_audited_calls(audit, (adapt_callable(connect_service), {}))
    assert result.status == "connection_required"
    assert marker in str(result.value)
    [item] = audit.get(user=BOB).json()["items"]
    detail = audit.get(f"/{item['action_id']}", user=BOB)
    assert detail.status_code == 200
    assert detail.json()["status"] == "failed"
    assert detail.json()["redacted_error_preview"] == "OAuth connection required"
    assert marker not in detail.text
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_cross_room_tool_previews_do_not_follow_invocation_room_acl(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The requester can fetch the other room's event; a peer in the invocation room cannot see it in audit."""
    marker = "fixture-other-room-content"
    event_id = "$target"

    async def room_access(context: ToolRuntimeContext, room_id: str) -> bool:
        assert context.requester_id == ALICE
        return ALICE in audit.member_rooms[room_id]

    audit.member_rooms[_OTHER].remove(BOB)
    monkeypatch.setattr(matrix_api, "room_access_allowed", room_access)
    client = AsyncMock()
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [{"type": "m.room.create", "state_key": "", "content": {}}],
        _OTHER,
    )
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        {
            "type": "m.room.message",
            "room_id": _OTHER,
            "event_id": event_id,
            "sender": ALICE,
            "origin_server_ts": now_ms(),
            "content": {"msgtype": "m.text", "body": marker},
        },
    )
    function = toolkit_function(matrix_api.MatrixApiTools(), "matrix_api_read", registered="matrix_api")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (function, {"action": "get_event", "room_id": _OTHER, "event_id": event_id}),
        client=client,
    )
    client.room_get_event.assert_awaited_once_with(_OTHER, event_id)
    assert result.status == "ok"
    assert marker in str(result.value)
    [item] = audit.get(user=BOB, room_id=ROOM).json()["items"]
    assert item["redacted_args_preview"] is None
    detail = audit.get(f"/{item['action_id']}", user=BOB)
    assert detail.status_code == 200
    assert detail.json()["redacted_result_preview"] is None
    assert all(value not in detail.text for value in (_OTHER, event_id, marker))
    assert audit.get(user=BOB, q=event_id).json()["items"] == []
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_native_tool_categories_and_refused_write_in_audit(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The category filter separates reads and writes; native errors do not reinterpret plugin results."""
    github = GithubTools(runtime_paths=audit.paths, credentials_manager=MagicMock(), worker_target=None)
    monkeypatch.setattr(github, "_ensure_authenticated", MagicMock())
    github_client = MagicMock()
    monkeypatch.setattr(GithubTools, "g", PropertyMock(return_value=github_client))
    create_issue = github_client.get_repo.return_value.create_issue
    create_issue.return_value = SimpleNamespace(
        id=1,
        number=2,
        title="Notes",
        body=None,
        html_url="https://example.org/2",
        state="open",
        created_at=datetime.now(UTC),
        user=SimpleNamespace(login="alice"),
    )
    native_write = toolkit_function(github, "github_write_issues", registered="github")
    messages = matrix_message.MatrixMessageTools()
    monkeypatch.setattr(messages, "_dispatch_action", AsyncMock(return_value='{"status":"ok","tool":"matrix_message"}'))
    monkeypatch.setattr(matrix_message, "room_access_allowed", AsyncMock(return_value=True))
    mixed = toolkit_function(messages, "matrix_message", registered="matrix_message")
    monkeypatch.setattr(matrix_api, "room_access_allowed", AsyncMock(return_value=False))
    refused = toolkit_function(matrix_api.MatrixApiTools(), "matrix_api_write", registered="matrix_api")

    async def plugin() -> str:
        return '{"status":"error","tool":"matrix_api"}'

    async def plugin_document() -> str:
        return '{"error":"a field in the document"}'

    assert native_write is not None
    assert mixed is not None
    assert refused is not None
    results = await _run_audited_calls(
        audit,
        (native_write, {"action": "create_issue", "repo_name": "example/repo", "title": "Notes"}),
        (mixed, {"action": "read"}),
        (mixed, {"action": "send", "message": "test"}),
        (refused, {"action": "send_event", "room_id": _NONMEMBER, "event_type": "m.room.message", "content": {}}),
        (replace(adapt_callable(plugin), registered_toolkit="example_plugin"), {}),
        (native_write, {"action": "edit_issue", "repo_name": "example/repo", "issue_number": 2}),
        (replace(adapt_callable(plugin_document), registered_toolkit="example_plugin"), {}),
    )
    create_issue.assert_called_once_with(title="Notes")
    github_client.get_repo.assert_called_once_with("example/repo")
    assert json.loads(str(results[3].value))["status"] == "error"
    assert json.loads(str(results[5].value)) == {"error": "Provide a title or body to update issue #2."}
    writes = audit.get(category="external_write").json()["items"]
    assert {(item["tool_name"], item["status"]) for item in writes} == {
        ("github_write_issues", "completed"),
        ("github_write_issues", "failed"),
        ("matrix_message", "completed"),
        ("matrix_api_write", "failed"),
    }
    reads = audit.get(category="tool_call").json()["items"]
    assert {item["tool_name"]: item["status"] for item in reads} == {
        "matrix_message": "completed",
        "plugin": "completed",
        "plugin_document": "completed",
    }
    for item in writes:
        if item["status"] == "failed":
            detail = audit.get(f"/{item['action_id']}").json()
            assert detail["redacted_error_preview"] == "Tool reported an error"
            assert detail["redacted_result_preview"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolkit", "provider", "arguments"),
    [
        ("google_drive", GoogleDriveTools, {"action": "upload"}),
        ("google_calendar", GoogleCalendarTools, {"action": "add_attendees"}),
        ("google_docs", GoogleDocsTools, {"action": "insert_text"}),
    ],
)
async def test_native_google_write_refusals_are_audit_failures(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str,
    provider: type[GoogleDriveTools | GoogleCalendarTools | GoogleDocsTools],
    arguments: dict[str, object],
) -> None:
    """Tool-specific validation errors are recorded without leaking the error object."""
    native = provider(runtime_paths=audit.paths, credentials_manager=MagicMock())
    monkeypatch.setattr(native, "_ensure_structured_auth", MagicMock(return_value=None))
    if isinstance(native, GoogleDriveTools):
        monkeypatch.setattr(native, "_write_scope_upgrade_result", MagicMock(return_value=None))
    function = toolkit_function(native, f"{toolkit}_write", registered=toolkit)
    assert function is not None
    [result] = await _run_audited_calls(audit, (function, arguments))
    assert result.status == "ok", result.failure_text
    assert set(json.loads(str(result.value))) == {"error"}
    [item] = audit.get(category="external_write", status="failed").json()["items"]
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["redacted_error_preview"] == "Tool reported an error"
    assert detail["redacted_result_preview"] is None


def test_both_transports_admit_only_client_sessions_and_never_cache(audit: AuditAPI) -> None:
    """Browser origins and server-verified Matrix identities both use the two-route client API."""
    record = action("visible")
    audit.store.write([record])
    https = TestClient(audit.https_app, base_url="https://mindroom.example.org")
    headers = {
        "Origin": _ORIGIN,
        "Authorization": f"Bearer {client_session_store(audit.https_app).create(ALICE).token}",
    }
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
    state = app_state(audit.https_app)
    state.room_history = None
    assert not audit.get().json()["items"]
    state.room_members = None
    for resp in (audit.get(), audit.get(room_id=_NONMEMBER), audit.get(f"/{fresh.detail.action_id}")):
        assert resp.status_code == 503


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


@pytest.mark.asyncio
@pytest.mark.parametrize("repair_available", [True, False])
async def test_audit_masks_approval_preview_after_a_sync_gap(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
    *,
    repair_available: bool,
) -> None:
    """A known redaction and an unrepaired gap both suppress approval content and its search matches."""
    runtime = _MultiAgentOrchestrator(runtime_paths=audit.paths, config=audit.config, api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    principal = journal.principal("helper@account")
    ref = (ROOM, "$card")
    row = action("approval", category="approval", event_id=ref[1], redacted_args_preview="fixture-preview")
    client = AsyncMock()
    redaction = nio.Event.parse_event(
        {
            "event_id": "$redaction",
            "sender": ALICE,
            "origin_server_ts": now_ms(),
            "type": "m.room.redaction",
            "redacts": ref[1],
            "content": {},
        },
    )
    assert isinstance(redaction, nio.Event)
    if repair_available:
        client.room_messages.return_value = nio.RoomMessagesResponse(ROOM, [redaction], "start", None)
    else:
        client.room_messages.side_effect = TimeoutError
    hydrator = ConversationHydrator(store=principal, runtime=MagicMock(client=client), self_sender="@helper:localhost")
    bot = MagicMock(first_sync_complete=True, conversation_reader=SimpleNamespace(hydrator=hydrator))
    bot.journal_principal.return_value = principal
    monkeypatch.setattr(runtime, "room_poster", lambda _room: bot)
    try:
        assert await record_room_history_recovery(principal, ROOM) is not None
        assert await journal.redacted_event_ids([ref]) == set()
        await asyncio.to_thread(audit.store.write, [row])
        bind_test_embedded_runtime(
            audit.https_app,
            activity_store=audit.store,
            redacted_event_ids=runtime.embedded_runtime().redacted_event_ids,
        )
        headers = {"Authorization": f"Bearer {client_session_store(audit.https_app).create(ALICE).token}"}
        async with AsyncClient(
            transport=ASGITransport(app=audit.https_app),
            base_url="https://example.org",
            headers=headers,
        ) as http:
            [item] = (await http.get(_PATH)).json()["items"]
            assert item["redacted_args_preview"] is None
            detail = (await http.get(f"{_PATH}/{row.detail.action_id}")).json()
            assert detail["summary"] == "[redacted]"
            assert detail["redacted_args_preview"] is None
            assert (await http.get(_PATH, params={"q": "fixture-preview"})).json()["items"] == []
        assert await journal.redacted_event_ids([ref]) == ({ref} if repair_available else set())
        assert client.room_messages.await_count == (1 if repair_available else 3)
    finally:
        await runtime.stop()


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
        state = app_state(audit.https_app)
        assert state.embedded is not None
        state.embedded = replace(state.embedded, redacted_event_ids=redactions)
        headers = {"Authorization": f"Bearer {client_session_store(audit.https_app).create(ALICE).token}"}
        async with AsyncClient(
            transport=ASGITransport(app=audit.https_app),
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
