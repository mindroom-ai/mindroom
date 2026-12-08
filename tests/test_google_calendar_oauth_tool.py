"""Tests for the Google Calendar OAuth-backed tool."""

# ruff: noqa: D103

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock, call

import pytest
from google.oauth2.credentials import Credentials as GoogleOAuthCredentials
from googleapiclient.errors import HttpError
from httplib2 import Response

from mindroom import constants
from mindroom import tools as _mindroom_tools  # noqa: F401  # registers built-in tool metadata
from mindroom.credentials.manager import CredentialsManager
from mindroom.custom_tools.google_calendar import GoogleCalendarTools
from mindroom.oauth.google import google_oauth_provider
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity, resolve_worker_target
from tests.agent_tool_helpers import toolkit_offers
from tests.oauth_test_utils import publish_oauth_credentials

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any


def _runtime_paths(tmp_path: Path, extra_env: dict[str, str] | None = None) -> constants.RuntimePaths:
    return constants.resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.test",
            **(extra_env or {}),
        },
    )


def _worker_target() -> ResolvedWorkerTarget:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    return resolve_worker_target("user_agent", "general", execution_identity=identity)


def test_google_calendar_missing_credentials_raises_structured_connect_instruction(tmp_path: Path) -> None:
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=_worker_target(),
    )

    with pytest.raises(OAuthConnectionRequired) as exc_info:
        tool._authenticate()

    assert exc_info.value.provider_id == "google_calendar"
    assert exc_info.value.connect_url is not None
    assert "/api/oauth/google_calendar/authorize?connect_token=" in exc_info.value.connect_url
    assert "@alice:example.org" not in str(exc_info.value)


def test_google_calendar_public_method_returns_structured_connect_instruction(tmp_path: Path) -> None:
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=_worker_target(),
    )

    result = json.loads(tool.google_calendar_read(action="list_calendars"))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_calendar"
    assert "/api/oauth/google_calendar/authorize?connect_token=" in result["connect_url"]

    result = json.loads(tool.google_calendar_read(action="list_events", limit=1))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_calendar"
    assert "/api/oauth/google_calendar/authorize?connect_token=" in result["connect_url"]

    result = _invite(tool)

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_calendar"


def test_google_calendar_loads_tokens_from_oauth_service(tmp_path: Path) -> None:
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    credentials_manager.save_credentials("google_calendar", {"calendar_id": "primary", "_source": "ui"})
    publish_oauth_credentials(
        google_oauth_provider("google_calendar"),
        {"token": "access-token", "refresh_token": "refresh-token", "_source": "oauth"},
        credentials_manager=credentials_manager,
        worker_target=None,
    )
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    token_data = tool._load_token_data()

    assert token_data is not None
    assert token_data["token"] == "access-token"  # noqa: S105
    assert "calendar_id" not in token_data


def test_google_calendar_default_config_enables_write_methods(tmp_path: Path) -> None:
    tool = get_tool_by_name(
        "google_calendar",
        _runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, GoogleCalendarTools)
    assert set(tool.functions) == {"google_calendar_read", "google_calendar_write"}
    assert set(toolkit_offers(tool, "google_calendar_write").parameters["properties"]["action"]["enum"]) == {
        "create_event",
        "update_event",
        "add_attendees",
        "delete_event",
        "quick_add_event",
        "move_event",
        "respond_to_event",
    }
    assert "https://www.googleapis.com/auth/calendar.events" in tool._oauth_provider.scopes
    assert "https://www.googleapis.com/auth/calendar" not in tool._oauth_provider.scopes


def test_google_calendar_allow_update_enables_write_methods(tmp_path: Path) -> None:
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    credentials_manager.save_credentials("google_calendar", {"allow_update": True, "_source": "ui"})

    tool = get_tool_by_name(
        "google_calendar",
        _runtime_paths(tmp_path),
        credentials_manager=credentials_manager,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, GoogleCalendarTools)
    assert set(tool.functions) == {"google_calendar_read", "google_calendar_write"}
    assert set(toolkit_offers(tool, "google_calendar_write").parameters["properties"]["action"]["enum"]) == {
        "create_event",
        "update_event",
        "add_attendees",
        "delete_event",
        "quick_add_event",
        "move_event",
        "respond_to_event",
    }
    assert "https://www.googleapis.com/auth/calendar.events" in tool._oauth_provider.scopes
    assert "https://www.googleapis.com/auth/calendar" not in tool._oauth_provider.scopes


def test_google_calendar_service_account_env_uses_upstream_auth(tmp_path: Path) -> None:
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(
            tmp_path,
            {"GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "service-account.json")},
        ),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=None,
    )

    assert tool._should_fallback_to_original_auth() is True


def test_google_calendar_instructions_name_only_offered_functions(tmp_path: Path) -> None:
    tool = get_tool_by_name(
        "google_calendar",
        _runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides={"allow_update": False},
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, GoogleCalendarTools)
    instructions = tool.instructions_for(tool.functions)
    assert "ISO format" in instructions
    assert "google_calendar_write" not in instructions


def test_google_calendar_allow_update_false_overrides_explicit_write_flags(tmp_path: Path) -> None:
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=None,
        allow_update=False,
        create_event=True,
        update_event=True,
        add_attendees=True,
        delete_event=True,
        quick_add_event=True,
        move_event=True,
        respond_to_event=True,
    )

    assert set(tool.functions) == {"google_calendar_read"}
    assert "google_calendar_write" not in tool.functions


def _write_capable_calendar_creds() -> GoogleOAuthCredentials:
    return GoogleOAuthCredentials(
        token="valid-access-token",  # noqa: S106
        refresh_token="valid-refresh-token",  # noqa: S106
        token_uri="https://oauth2.googleapis.com/token",  # noqa: S106
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        scopes=("https://www.googleapis.com/auth/calendar",),
        expiry=datetime(2100, 1, 1),  # noqa: DTZ001
    )


@pytest.mark.parametrize(
    "readonly_scope",
    [
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/calendar.events.readonly",
    ],
)
def test_google_calendar_readonly_scopes_reject_write_operations_even_with_write_creds(
    tmp_path: Path,
    readonly_scope: str,
) -> None:
    write_capable_creds = _write_capable_calendar_creds()

    with pytest.raises(ValueError, match="write operations"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            scopes=[readonly_scope],
        )

    read_only_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        allow_update=False,
        list_calendars=readonly_scope == "https://www.googleapis.com/auth/calendar.readonly",
        check_availability=readonly_scope == "https://www.googleapis.com/auth/calendar.readonly",
        scopes=[readonly_scope],
    )
    assert set(read_only_tool.functions) == {"google_calendar_read"}
    assert "google_calendar_write" not in read_only_tool.functions


def test_google_calendar_granular_events_write_scope_allows_writes(tmp_path: Path) -> None:
    full_granular_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        scopes=[
            "https://www.googleapis.com/auth/calendar.events",
            "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
            "https://www.googleapis.com/auth/calendar.freebusy",
        ],
    )
    assert set(full_granular_tool.functions) == {"google_calendar_read", "google_calendar_write"}

    events_only_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        list_calendars=False,
        check_availability=False,
        scopes=["https://www.googleapis.com/auth/calendar.events"],
    )
    assert set(events_only_tool.functions) == {"google_calendar_read", "google_calendar_write"}
    read_enum = toolkit_offers(events_only_tool, "google_calendar_read").parameters["properties"]["action"]["enum"]
    assert "list_calendars" not in read_enum
    assert "check_availability" not in read_enum

    with pytest.raises(ValueError, match="list_calendars"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            scopes=["https://www.googleapis.com/auth/calendar.events"],
        )


def test_google_calendar_narrow_read_scopes_only_authorize_matching_endpoints(tmp_path: Path) -> None:
    write_capable_creds = _write_capable_calendar_creds()

    with pytest.raises(ValueError, match="event read"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            allow_update=False,
            scopes=["https://www.googleapis.com/auth/calendar.freebusy"],
        )

    no_event_reads = {
        "allow_update": False,
        "list_events": False,
        "get_event": False,
        "fetch_all_events": False,
        "find_available_slots": False,
        "get_event_attendees": False,
        "search_events": False,
    }
    with pytest.raises(ValueError, match="list_calendars"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            **no_event_reads,
            list_calendars=True,
            check_availability=False,
            scopes=["https://www.googleapis.com/auth/calendar.freebusy"],
        )

    freebusy_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        **no_event_reads,
        list_calendars=False,
        check_availability=True,
        scopes=["https://www.googleapis.com/auth/calendar.freebusy"],
    )
    assert set(freebusy_tool.functions) == {"google_calendar_read"}
    assert toolkit_offers(freebusy_tool, "google_calendar_read").parameters["properties"]["action"]["enum"] == [
        "check_availability",
    ]
    assert "disabled" in json.loads(freebusy_tool.google_calendar_read(action="list_calendars"))["error"]

    with pytest.raises(ValueError, match="event read"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            allow_update=False,
            scopes=["https://www.googleapis.com/auth/calendar.calendarlist.readonly"],
        )

    with pytest.raises(ValueError, match="event read"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            allow_update=False,
            list_events=False,
            fetch_all_events=False,
            find_available_slots=False,
            get_event_attendees=False,
            search_events=False,
            list_calendars=False,
            check_availability=False,
            get_event=True,
            scopes=["https://www.googleapis.com/auth/calendar.calendarlist.readonly"],
        )

    with pytest.raises(ValueError, match="check_availability"):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            **no_event_reads,
            list_calendars=False,
            check_availability=True,
            scopes=["https://www.googleapis.com/auth/calendar.calendarlist.readonly"],
        )

    calendar_list_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        **no_event_reads,
        list_calendars=True,
        check_availability=False,
        scopes=["https://www.googleapis.com/auth/calendar.calendarlist.readonly"],
    )
    assert set(calendar_list_tool.functions) == {"google_calendar_read"}
    assert toolkit_offers(calendar_list_tool, "google_calendar_read").parameters["properties"]["action"]["enum"] == [
        "list_calendars",
    ]


def test_google_calendar_explicit_none_toggles_disable_operations(tmp_path: Path) -> None:
    tool = get_tool_by_name(
        "google_calendar",
        _runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides={"allow_update": None},
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )
    assert isinstance(tool, GoogleCalendarTools)
    assert set(tool.functions) == {"google_calendar_read"}

    partial_write_tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_write_capable_calendar_creds(),
        create_event=None,
        add_attendees=False,
    )
    offered = toolkit_offers(partial_write_tool, "google_calendar_write")
    assert "create_event" not in offered.parameters["properties"]["action"]["enum"]
    assert "update_event" in offered.parameters["properties"]["action"]["enum"]
    assert "add_attendees" not in offered.parameters["properties"]["action"]["enum"]
    assert {"occurrence_start", "send_updates"}.isdisjoint(offered.parameters["properties"])
    assert "disabled" in json.loads(partial_write_tool.google_calendar_write(action="add_attendees"))["error"]
    assert "disabled" in json.loads(partial_write_tool.google_calendar_write(action="create_event"))["error"]


@pytest.mark.parametrize(
    ("filter_kwargs", "expected_match"),
    [
        ({"exclude_tools": ["delete_event"]}, "google_calendar_write"),
        ({"include_tools": ["list_events"]}, "google_calendar_read"),
        ({"exclude_tools": ["nonexistent_calendar_fn"]}, "unknown function"),
        ({"include_tools": ["nonexistent_calendar_fn"]}, "unknown function"),
    ],
)
def test_google_calendar_constructor_rejects_retired_and_unknown_tool_filters(
    tmp_path: Path,
    filter_kwargs: dict[str, list[str]],
    expected_match: str,
) -> None:
    """Direct GoogleCalendarTools constructors fail closed on retired or unknown include/exclude tool names."""
    with pytest.raises(ValueError, match=expected_match):
        GoogleCalendarTools(
            runtime_paths=_runtime_paths(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=_write_capable_calendar_creds(),
            **filter_kwargs,
        )


def test_google_calendar_default_max_results_caps_provider_requests_at_20(tmp_path: Path) -> None:
    """GoogleCalendarTools defaults max_results to 20 and caps provider request sizes accordingly."""
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_write_capable_calendar_creds(),
    )
    assert tool.max_results == 20

    service = MagicMock()
    service.events.return_value.list.return_value.execute.return_value = {"items": []}
    service.calendarList.return_value.list.return_value.execute.return_value = {"items": []}
    tool.service = service

    tool.google_calendar_read(action="list_events", limit=50)
    tool.google_calendar_read(action="search_events", query="standup", limit=50)
    tool.google_calendar_read(action="list_calendars")

    event_max_results = [call.kwargs["maxResults"] for call in service.events.return_value.list.call_args_list]
    assert event_max_results == [20, 20]
    assert service.calendarList.return_value.list.call_args.kwargs["maxResults"] == 20


@pytest.fixture
def calendar_events(tmp_path: Path) -> tuple[GoogleCalendarTools, MagicMock]:
    tool = GoogleCalendarTools(
        runtime_paths=_runtime_paths(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_write_capable_calendar_creds(),
    )
    service = MagicMock()
    tool.service = service
    events = service.events.return_value
    events.patch.return_value.headers = {}
    return tool, events


def _invite(tool: GoogleCalendarTools, **overrides: Any) -> dict[str, Any]:  # noqa: ANN401
    arguments = {"action": "add_attendees", "event_id": "event", "attendees": ["guest@example.com"], **overrides}
    return json.loads(tool.google_calendar_write(**arguments))


@pytest.mark.parametrize("policy", [None, "none", "all", "externalOnly"])
def test_add_attendees_merges_without_replacing_guest_metadata(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    policy: Literal["none", "all", "externalOnly"] | None,
) -> None:
    tool, events = calendar_events
    guest = {
        "email": "Owner@example.com",
        "displayName": "Owner",
        "responseStatus": "accepted",
        "optional": True,
        "comment": "I'll be there",
        "additionalGuests": 1,
        "organizer": True,
        "resource": False,
    }
    existing = [guest, {"id": "room", "resource": True}]
    target = {"etag": '"v1"', "attendees": existing, "recurringEventId": "series"}
    events.get.return_value.execute.return_value = target
    before = deepcopy(target)
    merged = [*before["attendees"], {"email": "New@example.com"}, {"email": "Last@example.com"}]
    updated = {**target, "attendees": merged, "etag": '"v2"'}
    events.patch.return_value.execute.return_value = updated

    result = _invite(
        tool,
        event_id="instance",
        send_updates=policy,
        attendees=[
            " owner@example.com ",
            "New@example.com",
            "OWNER@example.com",
            "new@example.com",
            "Last@example.com",
        ],
    )

    events.get.assert_called_once_with(calendarId="primary", eventId="instance")
    events.instances.assert_not_called()
    events.patch.assert_called_once_with(
        calendarId="primary",
        eventId="instance",
        body={"attendees": merged},
        sendUpdates=policy or "none",
    )
    assert events.patch.return_value.headers == {"If-Match": '"v1"'}
    assert events.patch.call_args.kwargs["body"]["attendees"][0] is not guest
    assert target == before
    assert result == {
        "event": updated,
        "target_event_id": "instance",
        "added_attendees": ["New@example.com", "Last@example.com"],
        "skipped_attendees": ["owner@example.com", "new@example.com"],
        "send_updates": policy or "none",
        "updated": True,
    }


def test_add_attendees_noop_does_not_patch_or_notify(calendar_events: tuple[GoogleCalendarTools, MagicMock]) -> None:
    tool, events = calendar_events
    target = {"etag": '"v1"', "attendees": [{"email": "Guest@example.com"}], "recurrence": ["RRULE:FREQ=DAILY"]}
    events.get.return_value.execute.return_value = target

    assert _invite(
        tool,
        event_id="series",
        attendees=["guest@example.com", "GUEST@example.com"],
        send_updates="all",
    ) == {
        "event": target,
        "target_event_id": "series",
        "added_attendees": [],
        "skipped_attendees": ["guest@example.com"],
        "send_updates": "none",
        "updated": False,
    }
    events.instances.assert_not_called()
    events.patch.assert_not_called()


@pytest.mark.parametrize("scenario", ["merge", "already added", "persistent conflict"])
def test_add_attendees_retries_one_precondition_failure(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    scenario: str,
) -> None:
    tool, events = calendar_events
    fresh_guests = [{"email": "Concurrent@example.com", "responseStatus": "accepted"}]
    if scenario == "already added":
        fresh_guests.append({"email": "GUEST@example.com"})
    fresh = {"etag": '"v2"', "attendees": fresh_guests}
    events.get.return_value.execute.side_effect = [{"etag": '"v1"'}, fresh]
    conflict = HttpError(Response({"status": "412"}), b"Precondition Failed")
    first, retry = MagicMock(headers={}), MagicMock(headers={})
    first.execute.side_effect = conflict
    merged = [*fresh_guests, {"email": "guest@example.com"}]
    updated = {"etag": '"v3"', "attendees": merged}
    retry.execute.return_value = updated
    if scenario == "persistent conflict":
        retry.execute.side_effect = conflict
    events.patch.side_effect = [first, retry]

    result = _invite(tool, send_updates="all")

    assert events.get.call_args_list == [call(calendarId="primary", eventId="event")] * 2
    assert first.headers == {"If-Match": '"v1"'}
    first.execute.assert_called_once_with()
    if scenario == "already added":
        assert events.patch.call_count == 1
        assert result == {
            "event": fresh,
            "target_event_id": "event",
            "added_attendees": [],
            "skipped_attendees": ["guest@example.com"],
            "send_updates": "none",
            "updated": False,
        }
    else:
        assert events.patch.call_count == 2
        events.patch.assert_called_with(
            calendarId="primary",
            eventId="event",
            body={"attendees": merged},
            sendUpdates="all",
        )
        assert retry.headers == {"If-Match": '"v2"'}
        retry.execute.assert_called_once_with()
        if scenario == "persistent conflict":
            assert "412" in result["error"]
        else:
            assert result["event"] == updated
            assert result["added_attendees"] == ["guest@example.com"]
            assert result["updated"] is True


@pytest.mark.parametrize("after_conflict", [False, True])
@pytest.mark.parametrize(
    ("event", "error"),
    [
        ({"etag": '"v1"', "status": "cancelled"}, "cancelled"),
        ({"etag": '"v1"', "attendeesOmitted": True}, "omitted"),
        ({}, "etag"),
        ({"etag": " "}, "etag"),
    ],
)
def test_add_attendees_refuses_unsafe_target(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    event: dict[str, object],
    error: str,
    after_conflict: bool,
) -> None:
    tool, events = calendar_events
    events.get.return_value.execute.side_effect = [{"etag": '"v0"'}, event] if after_conflict else [event]
    events.patch.return_value.execute.side_effect = HttpError(Response({"status": "412"}), b"Precondition Failed")

    result = _invite(tool)

    assert error in result["error"]
    assert events.patch.call_count == int(after_conflict)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"event_id": " "}, "event_id"),
        ({"attendees": None}, "attendees"),
        ({"attendees": []}, "attendees"),
        ({"attendees": "guest@example.com"}, "attendees"),
        ({"attendees": [None]}, "attendees"),
        ({"attendees": ["good@example.com", "not-an-email"]}, "email"),
        ({"attendees": ["Name <guest@example.com>"]}, "email"),
        ({"send_updates": ""}, "send_updates"),
        ({"send_updates": "external"}, "send_updates"),
        ({"occurrence_start": "2026-02-30"}, "occurrence_start"),
        ({"occurrence_start": "2026-06-12T25:00:00Z"}, "occurrence_start"),
        ({"notify_attendees": False}, "notify_attendees"),
        ({"title": ""}, "title"),
        ({"start_date": "2026-06-12"}, "start_date"),
        ({"add_google_meet_link": False}, "add_google_meet_link"),
        ({"action": "update_event", "send_updates": "none"}, "send_updates"),
        ({"action": "delete_event", "occurrence_start": "2026-06-12"}, "occurrence_start"),
    ],
)
def test_add_attendees_validates_arguments_before_google_requests(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    kwargs: dict[str, Any],
    error: str,
) -> None:
    tool, events = calendar_events
    assert error in _invite(tool, **kwargs)["error"]
    assert events.mock_calls == []


@pytest.mark.parametrize(
    ("occurrence_start", "original", "different_original", "query_start"),
    [
        (
            "2026-06-12T16:00:00Z",
            {"dateTime": "2026-06-12T09:00:00-07:00"},
            {"dateTime": "2026-06-12T09:00:00Z"},
            "2026-06-12T16:00:00+00:00",
        ),
        (
            "2026-06-12T09:00:00",
            {"dateTime": "2026-06-12T16:00:00Z"},
            {"date": "2026-06-12"},
            "2026-06-12T16:00:00+00:00",
        ),
        ("2026-06-12", {"date": "2026-06-12"}, {"dateTime": "2026-06-12T00:00:00Z"}, "2026-06-12"),
    ],
)
def test_add_attendees_resolves_moved_occurrence_across_pages_and_reads_canonical_instance(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    occurrence_start: str,
    original: dict[str, str],
    different_original: dict[str, str],
    query_start: str,
) -> None:
    tool, events = calendar_events
    master = {"recurrence": ["RRULE:FREQ=WEEKLY"], "start": {**original, "timeZone": "America/Los_Angeles"}}
    existing = {"email": "canonical@example.com", "responseStatus": "tentative"}
    events.get.return_value.execute.side_effect = [master, {"etag": '"instance-etag"', "attendees": [existing]}]
    # Moved from Friday to Monday, outside a one-day window around the original start.
    moved_start = {field: value.replace("2026-06-12", "2026-06-15") for field, value in original.items()}
    events.instances.return_value.execute.side_effect = [
        {
            "items": [{"id": "wrong", "start": original, "originalStartTime": different_original}],
            "nextPageToken": "next",
        },
        {"items": [{"id": "instance", "start": moved_start, "originalStartTime": original}]},
    ]
    events.patch.return_value.execute.return_value = {"id": "instance"}

    result = _invite(tool, event_id="series", occurrence_start=occurrence_start)

    assert result["target_event_id"] == "instance"
    assert events.get.call_args_list == [
        call(calendarId="primary", eventId=event_id) for event_id in ("series", "instance")
    ]
    filters = {"calendarId": "primary", "eventId": "series", "originalStart": query_start, "showDeleted": True}
    assert events.instances.call_args_list == [call(**filters), call(**filters, pageToken="next")]
    events.patch.assert_called_once_with(
        calendarId="primary",
        eventId="instance",
        body={"attendees": [existing, {"email": "guest@example.com"}]},
        sendUpdates="none",
    )
    assert events.patch.return_value.headers == {"If-Match": '"instance-etag"'}


@pytest.mark.parametrize(
    ("master", "occurrence_start", "error"),
    [
        ({}, "2026-06-12", "series master"),
        ({"recurrence": ["RRULE:FREQ=DAILY"], "recurringEventId": "parent"}, "2026-06-12", "series master"),
        ({"recurrence": ["RRULE:FREQ=DAILY"]}, "2026-06-12T09:00:00", "offset"),
        (
            {"recurrence": ["RRULE:FREQ=DAILY"], "start": {"timeZone": "America/Los_Angeles"}},
            "2026-11-01T01:30:00",
            "ambiguous",
        ),
        (
            {"recurrence": ["RRULE:FREQ=DAILY"], "start": {"timeZone": "America/Los_Angeles"}},
            "2026-03-08T02:30:00",
            "nonexistent",
        ),
    ],
)
def test_add_attendees_rejects_invalid_occurrence_target(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    master: dict[str, object],
    occurrence_start: str,
    error: str,
) -> None:
    tool, events = calendar_events
    events.get.return_value.execute.return_value = master
    result = _invite(tool, event_id="event", occurrence_start=occurrence_start)
    assert error in result["error"]
    events.instances.assert_not_called()
    events.patch.assert_not_called()


@pytest.mark.parametrize("scenario", ["no match", "multiple", "cancelled"])
def test_add_attendees_requires_exactly_one_active_occurrence(
    calendar_events: tuple[GoogleCalendarTools, MagicMock],
    scenario: str,
) -> None:
    tool, events = calendar_events
    events.get.return_value.execute.return_value = {"recurrence": ["RRULE:FREQ=DAILY"]}
    match = {"id": "instance", "originalStartTime": {"date": "2026-06-12"}}
    pages = {
        "no match": [{"items": [{**match, "originalStartTime": {"date": "2026-06-13"}}]}],
        "multiple": [{"items": [match], "nextPageToken": "next"}, {"items": [{**match, "id": "other"}]}],
        "cancelled": [{"items": [{**match, "status": "cancelled"}]}],
    }
    events.instances.return_value.execute.side_effect = pages[scenario]

    result = _invite(tool, event_id="series", occurrence_start="2026-06-12")

    assert scenario in result["error"].lower()
    events.get.assert_called_once_with(calendarId="primary", eventId="series")
    events.patch.assert_not_called()
