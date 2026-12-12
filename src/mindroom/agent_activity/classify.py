"""Source identifiers and an explicit list of externally writing tools."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mindroom.config.main import Config

    from .models import ActionCategory, AgentScope

__all__ = ["SourceKind", "action_id", "agent_scope", "category_for"]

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


def category_for(source: SourceKind, tool_name: str | None, tool_action: str | None = None) -> ActionCategory:
    """Classify a primary execution boundary into one of the five public categories."""
    match source:
        case "tool":
            if tool_name == "matrix_message" and tool_action in ("send", "edit", "react"):
                return "external_write"
            return "external_write" if tool_name in _EXTERNAL_WRITES else "tool_call"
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
