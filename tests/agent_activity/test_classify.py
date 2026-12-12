"""Classification rules for native tools, independent of tool execution."""

from __future__ import annotations

import json

import pytest

from mindroom.agent_activity.classify import (
    _EXTERNAL_WRITE_ACTIONS,
    _EXTERNAL_WRITES,
    category_for,
    native_tool_reported_error,
)
from mindroom.tool_system.registry import builtin_tool_registry


@pytest.mark.parametrize(
    ("toolkit", "name", "output"),
    [
        ("telegram", "telegram_send", {"status": "error", "message": "provider detail"}),
        ("linear", "linear_write", {"error": "provider detail"}),
        ("notion", "notion_write", {"error": "provider detail", "success": False}),
        ("notion", "notion_search", {"error": "provider detail", "success": False, "message": "provider response"}),
        ("egress_credentials", "request_secret", {"status": "error", "message": "detail", "link": "link"}),
        ("daytona", "daytona_files", {"status": "error", "message": "provider detail"}),
        ("boxd", "boxd_files", {"status": "error", "message": "provider detail"}),
        ("twilio", "twilio_read", {"error": "provider detail"}),
        ("slack", "slack_send", {"status": "error", "tool": "slack", "message": "provider detail"}),
        (
            "room_files",
            "write_room_file",
            {"status": "error", "tool": "room_files", "code": "not_joined", "message": "Room access denied."},
        ),
        (
            "custom_api",
            "custom_api_request",
            {"status_code": 403, "headers": {}, "data": {}, "error": "Request failed"},
        ),
        ("spotify", "spotify_play", {"error": {"status": 403, "message": "provider detail"}}),
        ("spotify", "spotify_play", {"error": "provider detail", "reason": "NO_ACTIVE_DEVICE"}),
        ("shopify", "shopify_store", {"error": [{"message": "provider detail"}]}),
    ],
)
def test_native_error_envelopes_only_apply_to_their_producers(
    toolkit: str,
    name: str,
    output: dict[str, object],
) -> None:
    """The same JSON in a successful raw-content result or a plugin result is not an audit failure."""
    for value in (output, json.dumps(output)):
        assert native_tool_reported_error((toolkit, name), value, is_builtin=True)
        assert not native_tool_reported_error((toolkit, name), value, is_builtin=False)
        for raw in (
            ("filesystem", "read_file"),
            ("shell", "run_shell_command"),
            ("website", "website_read_url"),
            ("browser", "browser_read"),
            ("duckdb", "duckdb_run_query"),
            ("terminal", "terminal_read"),
        ):
            assert not native_tool_reported_error(raw, value, is_builtin=True)


def test_native_write_inventory_uses_only_offered_functions() -> None:
    """Canonical names match registry declarations; read actions and query tools stay tool calls."""
    offered = {name for entry in builtin_tool_registry().entries.values() for name in entry.function_names or ()}
    assert _EXTERNAL_WRITES | _EXTERNAL_WRITE_ACTIONS.keys() <= offered
    assert category_for("tool", "custom_api_request", "GET") == "tool_call"
    assert category_for("tool", "custom_api_request", "POST") == "external_write"
    assert category_for("tool", "thread_tags", "list") == "tool_call"
    assert category_for("tool", "thread_tags", "tag") == "external_write"
    for name in (
        "bitbucket_read",
        "shopify_store",
        "shopify_analytics",
        "zendesk_search",
        "homeassistant_read",
        "write_file",
    ):
        assert category_for("tool", name) == "tool_call"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("write_room_file", "external_write"),
        ("move_room_file", "external_write"),
        ("delete_room_file", "external_write"),
        ("restore_room_file_version", "external_write"),
        ("list_room_files", "tool_call"),
        ("list_room_file_versions", "tool_call"),
        ("read_room_file", "tool_call"),
    ],
)
def test_room_files_classify_mutations_to_shared_room_state(name: str, expected: str) -> None:
    """Room file mutations affect other room members even though storage is local."""
    assert category_for("tool", name) == expected


def test_room_file_content_is_not_a_reported_error() -> None:
    """A successful read nests file content, even if that content looks like a native failure."""
    content = json.dumps({"status": "error", "tool": "room_files", "message": "example document"})
    output = json.dumps({"status": "ok", "tool": "room_files", "encoding": "utf-8", "content": content})
    assert not native_tool_reported_error(("room_files", "read_room_file"), output, is_builtin=True)


@pytest.mark.parametrize(
    ("name", "writes", "read"),
    [
        ("polls", ("create", "edit", "close"), "get"),
        ("reminders", ("create", "update", "cancel"), "list"),
    ],
)
def test_poll_and_reminder_mutations_are_external_writes(name: str, writes: tuple[str, ...], read: str) -> None:
    """Only the mutating actions of these mixed dispatchers are external writes."""
    assert category_for("tool", name, read) == "tool_call"
    for action in writes:
        assert category_for("tool", name, action) == "external_write"


@pytest.mark.parametrize(
    ("name", "writes", "reads"),
    [
        ("boxd_files", ("create_file", "delete_file"), (None,)),
        ("daytona_files", ("create_file", "delete_file"), (None,)),
        ("e2b_files", ("write", "upload"), ("download", "download_png", "download_chart")),
        ("mem0_add", (None,), ()),
        ("mem0_delete_all", (None,), ()),
        ("mem0_read", (), ("search", "get_all")),
    ],
)
def test_hosted_writes_only(name: str, writes: tuple[str | None, ...], reads: tuple[str | None, ...]) -> None:
    """Only actions that mutate remote sandbox files or hosted memory are external writes."""
    for action in writes:
        assert category_for("tool", name, action) == "external_write"
    for action in reads:
        assert category_for("tool", name, action) == "tool_call"


@pytest.mark.parametrize(
    ("toolkit", "name", "failure", "success"),
    [
        (
            "discord",
            "discord_manage",
            "Discord API error (403): private",
            "Message 1 deleted successfully from channel 2",
        ),
        ("twilio", "twilio_send", "Twilio rejected the SMS (HTTP 400).", "SMS sent. SID: 123"),
        ("cal_com", "cal_com_write", "Failed to cancel booking: private", "Booking cancelled successfully."),
        ("zep", "zep_add_message", "Error adding message: private", "Message added to Zep memory."),
    ],
)
def test_native_text_errors_do_not_match_successes(toolkit: str, name: str, failure: str, success: str) -> None:
    """Plain-text provider failures use toolkit-specific signatures."""
    assert native_tool_reported_error((toolkit, name), failure, is_builtin=True)
    assert not native_tool_reported_error((toolkit, name), success, is_builtin=True)
    assert not native_tool_reported_error((toolkit, name), failure, is_builtin=False)
