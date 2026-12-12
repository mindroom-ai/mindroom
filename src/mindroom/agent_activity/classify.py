"""Classify audit sources, tool outcomes, and attribution."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mindroom.config.main import Config

    from .models import ActionCategory, AgentScope

__all__ = ["SourceKind", "action_id", "agent_scope", "category_for", "native_tool_reported_error"]

SourceKind = Literal[
    "tool",
    "approval",
    "delegation",
    "schedule",
    "automation",
    "external_trigger",
    "reactive_trigger",
    "matrix_user_write",
]
_NAMESPACES = {
    "tool": "tc",
    "approval": "ap",
    "delegation": "dg",
    "schedule": "sc",
    "automation": "au",
    "external_trigger": "et",
    "reactive_trigger": "rt",
    "matrix_user_write": "ew",
}
# Do not infer a write from a plugin's choice of suffix, or treat an entire read/write toolkit as writes.
_EXTERNAL_WRITES = frozenset(
    {
        "matrix_api_write",
        "matrix_user_write",
        "matrix_voice_message",
        "smtp_send_email",
        "aws_ses_send_email",
        "resend_send_email",
        "slack_send",
        "slack_manage",
        "gmail_draft",
        "gmail_send",
        "gmail_send_to_self",
        "gmail_manage",
        "gmail_filters",
        "google_drive_write",
        "google_docs_write",
        "google_sheets_write",
        "google_tasks_write",
        "microsoft_files_write",
        "microsoft_onenote_write",
        "microsoft_sharepoint_write",
        "microsoft_teams_send",
        "microsoft_todo_write",
        "outlook_mail_create_draft",
        "outlook_mail_send_message",
        "outlook_mail_manage",
        "github_write_issues",
        "github_write_pr",
        "github_write_repo",
        "jira_write",
        "confluence_write",
        "email_invite_write",
        "google_calendar_write",
        "outlook_calendar_write",
    },
)
_ERROR_OBJECT_TOOLKITS = frozenset(
    {"github", "gmail", "google_calendar", "google_docs", "google_drive", "google_sheets", "google_tasks"},
)
_EMAIL_SENDERS = frozenset(
    {("email", "smtp_send_email"), ("aws_ses", "aws_ses_send_email"), ("resend", "resend_send_email")},
)
_SHEETS_VALIDATION_ERRORS = frozenset(
    {
        "Spreadsheet ID and range must be provided either in constructor or method call",
        "title must be provided for create",
        "Spreadsheet ID and range_name must be provided in update call",
        "data must be provided in update call",
        "spreadsheet_id must be provided for batch_update",
        "requests must be provided for batch_update",
        "spreadsheet_id must be provided for duplicate",
    },
)
_SHEETS_ERROR_PREFIXES = (
    "Error reading Google Sheet: ",
    "Error creating Google Sheet: ",
    "Error updating Google Sheet: ",
    "Error duplicating spreadsheet via Drive API: ",
    "Error: Google Sheets action ",
    "Error: Unsupported Google Sheets write action ",
)


def _gmail_text_error(function_name: str, result: str) -> bool:
    """Gmail reserves these prefixes for provider failures, not messages or successful label edits."""
    return result.startswith(("HTTP Error ", "Error ", "Unexpected error ", "Unexpected error:")) or (
        function_name == "gmail_manage"
        and (
            result.startswith(("LABEL DELETION REQUIRES CONFIRMATION.", "Cannot delete system label "))
            or (result.startswith("Label '") and result.endswith("' not found."))
        )
    )


def native_tool_reported_error(tool: tuple[str | None, str], result: object, *, is_builtin: bool) -> bool:
    """Recognize native failure contracts without interpreting arbitrary plugin output."""
    if not is_builtin:
        return False
    toolkit, function_name = tool
    uses_error_object = toolkit in _ERROR_OBJECT_TOOLKITS
    if isinstance(result, str):
        if tool in _EMAIL_SENDERS:
            return result != "Email sent."
        if tool == ("email_invite", "email_invite_write"):
            return result.startswith("Error:")
        if (toolkit == "gmail" and _gmail_text_error(function_name, result)) or (
            toolkit == "google_sheets"
            and (result in _SHEETS_VALIDATION_ERRORS or result.startswith(_SHEETS_ERROR_PREFIXES))
        ):
            return True
        if '"error"' in result and (uses_error_object or '"status"' in result):
            with suppress(ValueError, RecursionError):
                result = json.loads(result)
    if not isinstance(result, dict):
        return False
    keys = result.keys()
    # Drive read/download refusals can include file metadata alongside the error.
    drive_refusal = tool == ("google_drive", "google_drive_read") and keys == {"error", "file"}
    object_error = uses_error_object and (keys == {"error"} or drive_refusal) and isinstance(result["error"], str)
    # Matrix tools, Slack, Microsoft Graph, and other custom built-ins use the shared tool/status envelope.
    status_error = result.get("status") == "error" and isinstance(result.get("tool"), str)
    return object_error or status_error


def category_for(source: SourceKind, tool_name: str | None, tool_action: str | None = None) -> ActionCategory:
    """Classify a primary execution boundary into one of the five public categories."""
    match source:
        case "tool":
            matrix_write = tool_name == "matrix_message" and tool_action in ("send", "edit", "react")
            return "external_write" if matrix_write or tool_name in _EXTERNAL_WRITES else "tool_call"
        case "matrix_user_write":
            return "external_write"
        case "approval" | "delegation":
            return source
        case _:
            return "schedule"


def action_id(source: SourceKind, *stable_key: str) -> str:
    """Hash framed IDs so provider-supplied IDs can't collide across scopes or enter a URL verbatim."""
    digest = hashlib.sha256(json.dumps(stable_key, separators=(",", ":")).encode()).hexdigest()
    return f"{_NAMESPACES[source]}:{digest}"


def agent_scope(config: Config, *names: str) -> tuple[AgentScope, tuple[str, ...]]:
    """Include restrictions of a team or execution owner as well as the acting agent."""
    agents = set(names)
    for name in names:
        if (team := config.teams.get(name)) is not None:
            agents.update(team.agents)
    personal = tuple(sorted(name for name in agents if config.generated_agent(name) is not None))
    # A team using any private member is requester-scoped too.
    if any((agent := config.agents.get(name)) is not None and agent.private is not None for name in agents):
        return "private", personal
    return ("personal" if personal else "shared"), personal
