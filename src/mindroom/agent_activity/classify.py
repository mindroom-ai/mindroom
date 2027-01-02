"""Classify audit sources, tool outcomes, and attribution."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mindroom.config.main import Config

    from .models import ActionCategory, AgentScope

__all__ = [
    "SourceKind",
    "ToolActivityOutcome",
    "action_id",
    "agent_scope",
    "category_for",
    "gui_tool_outcome",
    "native_tool_reported_error",
]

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
# Only canonical native functions belong here. A dispatcher with reads and writes needs an action check.
_EXTERNAL_WRITES = frozenset(
    {
        "aws_lambda_invoke_function",
        "aws_ses_send_email",
        "bitbucket_create_repository",
        "cal_com_write",
        "cartesia_localize_voice",
        "clickup_write",
        "confluence_write",
        "discord_manage",
        "discord_send",
        "email_invite_write",
        "github_write_issues",
        "github_write_pr",
        "github_write_repo",
        "gmail_draft",
        "gmail_filters",
        "gmail_manage",
        "gmail_send",
        "gmail_send_to_self",
        "google_calendar_write",
        "google_docs_write",
        "google_drive_write",
        "google_sheets_write",
        "google_tasks_write",
        "homeassistant_control",
        "jira_write",
        "linear_write",
        "matrix_api_write",
        "matrix_user_write",
        "matrix_voice_message",
        "mem0_add",
        "mem0_delete_all",
        "microsoft_files_write",
        "microsoft_onenote_write",
        "microsoft_sharepoint_write",
        "microsoft_teams_send",
        "microsoft_todo_write",
        "move_thread",
        "notion_write",
        "open_ui",
        "outlook_calendar_write",
        "outlook_mail_create_draft",
        "outlook_mail_manage",
        "outlook_mail_send_message",
        "publish_report",
        "react",
        "reddit_write",
        "resend_send_email",
        "revoke_public_report",
        "set_thread_summary",
        "show_canvas",
        "slack_manage",
        "slack_send",
        "smtp_send_email",
        "spotify_play",
        "spotify_playlist_write",
        "telegram_manage",
        "telegram_send",
        "thread_resolution",
        "thread_snooze",
        "todoist_write",
        "trello_write",
        "twilio_send",
        "webex_send",
        "whatsapp_send",
        "x_write",
        "zep_add_message",
        "zoom_manage",
    },
)
_EXTERNAL_WRITE_ACTIONS = {
    "attachment": frozenset({"inline_image"}),
    "boxd_files": frozenset({"create_file", "delete_file"}),
    "contacts_write": frozenset({"request", "accept", "decline", "remove"}),
    "custom_api_request": frozenset({"POST", "PUT", "PATCH", "DELETE"}),
    "daytona_files": frozenset({"create_file", "delete_file"}),
    "e2b_files": frozenset({"write", "upload"}),
    "matrix_message": frozenset({"send", "edit", "react"}),
    "personal_status": frozenset({"set", "clear"}),
    "polls": frozenset({"create", "edit", "close"}),
    "reminders": frozenset({"create", "update", "cancel"}),
    "thread_links": frozenset({"link", "unlink"}),
    "thread_tags": frozenset({"tag", "untag"}),
}
# Parse only reserved envelopes from known producers. Raw files, commands, database rows, web content,
# and plugin results may themselves contain JSON that looks like a failure.
_ERROR_OBJECT_TOOLKITS = frozenset(
    {
        "bitbucket",
        "brandfetch",
        "browserbase",
        "cal_com",
        "clickup",
        "custom_api",
        "exa",
        "github",
        "gmail",
        "google_bigquery",
        "google_calendar",
        "google_docs",
        "google_drive",
        "google_maps",
        "google_sheets",
        "google_tasks",
        "homeassistant",
        "linear",
        "openweather",
        "reddit",
        "serper",
        "shopify",
        "spotify",
        "todoist",
        "trello",
        "twilio",
        "webex",
        "whatsapp",
        "wikipedia",
        "x",
        "zendesk",
        "zoom",
    },
)
_STATUS_MESSAGE_TOOLKITS = frozenset({"boxd", "daytona", "e2b", "egress_credentials", "telegram", "temporary_secrets"})
_TAGGED_STATUS_TOOLKITS = frozenset(
    {
        "atlassian",
        "attachments",
        "callback_manager",
        "chat_ui",
        "desktop",
        "dynamic_tools",
        "matrix_api",
        "matrix_message",
        "matrix_room",
        "matrix_user",
        "matrix_voice_message",
        "microsoft_files",
        "microsoft_meetings",
        "microsoft_onenote",
        "microsoft_people",
        "microsoft_sharepoint",
        "microsoft_teams",
        "microsoft_todo",
        "outlook_calendar",
        "outlook_mail",
        "personal_status",
        "polls",
        "react",
        "reminders",
        "report_publishing",
        "script",
        "shared_directories",
        "slack",
        "stop_reply",
        "thread_model",
        "thread_move",
        "thread_resolution",
        "thread_snooze",
        "thread_summary",
        "thread_links",
        "thread_tags",
        "triggers",
        "usage_stats",
    },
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


# Match text only in toolkits whose successful results use a different format (structured or fixed prose).
_TEXT_ERROR_PREFIXES = {
    "agent_manager": ("Error: ",),
    "aws_lambda": ("Error listing functions: ", "Error invoking function: "),
    "cal_com": (
        "Error: ",
        "Failed to fetch slots: ",
        "Failed to fetch bookings: ",
        "Failed to create booking: ",
        "Failed to reschedule booking: ",
        "Failed to cancel booking: ",
    ),
    "cartesia": ("Error generating speech: ",),
    "compact_context": ("Error: ",),
    "config_manager": ("Error ", "Error: "),
    "contacts": ("Error: ",),
    "discord": ("Discord API error (", "Discord request failed: ", "Error: "),
    "eleven_labs": ("Error: ",),
    "email_invite": ("Error:",),
    "exa": ("Error: ",),
    "fal": ("Error: ", "Unsupported type in result: "),
    "file_generation": ("Error: ", "Error generating "),
    # Reads are numbered, writes confirm the action, and listings/searches qualify paths with these prefixes.
    "filesystem": ("Error: ", "Error "),
    "financial_datasets_api": ("Error: ", "Error making request to ", "Unsupported action: "),
    "firecrawl": ("Error searching with the Firecrawl tool: ",),
    "gemini": ("Failed to generate image: ", "Failed to generate video: "),
    "giphy": ("HTTP error occurred: ", "An error occurred: "),
    "groq": ("Failed to generate speech with Groq: ",),
    "hackernews": ("Error: ", "Error fetching stories: ", "Error getting user details: "),
    "knowledge_graph": ("Error: ",),
    "lumalabs": ("Error: ", "Generation failed: ", "Video generation timed out after "),
    "mem0": (
        "Error searching memory: ",
        "Error getting all memories: ",
        "Error adding memory: ",
        "Error deleting all memories: ",
    ),
    "memory": (
        "Error: ",
        "Failed to store memory: ",
        "Failed to search memories: ",
        "Failed to list memories: ",
        "Failed to get memory: ",
        "Failed to update memory: ",
        "Failed to delete memory: ",
    ),
    "modelslabs": ("Error: ",),
    "newspaper": ("Error reading article from ",),
    "oauth_connections": ("Error: ",),
    "pubmed": ("Could not fetch articles. Error: ",),
    "replicate": ("Error: ", "Unexpected output type: "),
    "scrapegraph": (
        "Error extracting from ",
        "Error converting ",
        "Error searching: ",
        "Error starting crawl of ",
        "Error: crawl timed out after ",
        "Error polling crawl ",
        "Error crawling ",
        "Error scraping ",
    ),
    "searchapi": ("Error: ",),
    "searxng": ("Error fetching results from searxng: ",),
    "self_config": ("Error: ", "Error saving configuration: "),
    "serpapi": ("Error searching for the query ",),
    "sleep": ("Sleep duration must be between ",),
    "spider": ("Error: ", "Error fetching results from spider: ", "Error fetching content from spider: "),
    "tinyfish": ("Error: ",),
    "todo": ("Error: ", "Invalid status '", "Invalid priority '"),
    "twilio": ("Twilio rejected the SMS (HTTP ",),
    "unsplash": ("Error: ", "Error executing Unsplash "),
    "workflow": ("Invalid workflow_write arguments:\n",),
    "yfinance": ("Error fetching ",),
    "youtube": ("Error getting video data: ", "Error getting captions for video: ", "Error generating timestamps: "),
    "zep": ("Error: ", "Error adding message: ", "Error reading Zep memory: "),
}
_TEXT_ERRORS = {
    "discord": {
        "Discord message deletion is disabled.",
        "Provide channel_id and message_id.",
        "Provide channel_id.",
        "Provide guild_id.",
        "Use a message limit between 1 and 100.",
    },
    "financial_datasets_api": {"API key not set"},
    "lumalabs": {"Async generation unsupported", "Failed to get generation ID"},
    "modelslabs": {"Please set the MODELS_LAB_API_KEY"},
    "replicate": {"API key is not set."},
    "twilio": {
        "Provide a non-empty message.",
        "Twilio credentials or settings are invalid.",
        "Use E.164 format for both phone numbers.",
    },
}
_TEXT_ERROR_FUNCTION_PREFIXES = {
    ("openai", "openai_generate_image"): ("Failed to generate image: ",),
    ("openai", "openai_generate_speech"): ("Failed to generate speech: ",),
}
_EXTENDED_ERROR_OBJECT_KEYS = {
    "calculator": ({"error", "operation"}, {"error", "operation", "result"}),
    "cartesia": ({"error", "detail"}, {"error", "type"}),
    # The first-party API wrapper nests the actual remote body under `data`.
    "custom_api": ({"status_code", "headers", "error"}, {"status_code", "headers", "data", "error"}),
    "duckduckgo": ({"error", "message", "query", "results"},),
    "oxylabs": ({"tool", "error", "context"},),
}
_JSON_ERROR_TOOLKITS = (
    _ERROR_OBJECT_TOOLKITS
    | _TAGGED_STATUS_TOOLKITS
    | _STATUS_MESSAGE_TOOLKITS
    | _EXTENDED_ERROR_OBJECT_KEYS.keys()
    | {"notion", "tinyfish", "visualization"}
)


def _native_text_error(tool: tuple[str, str], result: str) -> bool:
    toolkit, name = tool
    if tool in _EMAIL_SENDERS:
        return result != "Email sent."
    if toolkit == "gmail":
        return _gmail_text_error(name, result)
    if toolkit == "google_sheets":
        return result in _SHEETS_VALIDATION_ERRORS or result.startswith(_SHEETS_ERROR_PREFIXES)
    prefixes = (*_TEXT_ERROR_PREFIXES.get(toolkit, ()), *_TEXT_ERROR_FUNCTION_PREFIXES.get(tool, ()))
    return result.startswith(prefixes) or result in _TEXT_ERRORS.get(toolkit, set())


def _native_status_error(toolkit: str, result: dict[str, object], registered_toolkit: str | None) -> bool:
    status = result.get("status")
    if status != "error" and not (toolkit == "desktop" and status == "setup_required"):
        return False
    if toolkit in _TAGGED_STATUS_TOOLKITS:
        # A named Atlassian connection reports its provider ID, not the canonical toolkit name.
        return result.get("tool") in (toolkit, registered_toolkit or toolkit)
    keys = result.keys()
    if toolkit in _STATUS_MESSAGE_TOOLKITS:
        return isinstance(result.get("message"), str) and (
            keys == {"status", "message"} or (toolkit == "egress_credentials" and keys == {"status", "message", "link"})
        )
    return toolkit == "visualization" and keys == {"chart_type", "error", "status"} and isinstance(result["error"], str)


def _native_error_object(tool: tuple[str, str], result: dict[str, object]) -> bool:
    toolkit, name = tool
    if tool == ("attachments", "view_file"):
        return result.get("view_status") == "error" and isinstance(result.get("message"), str)
    keys = result.keys()
    error = result.get("error")
    if isinstance(error, str):
        return (
            (toolkit in _ERROR_OBJECT_TOOLKITS and keys == {"error"})
            or keys in _EXTENDED_ERROR_OBJECT_KEYS.get(toolkit, ())
            or (tool == ("google_drive", "google_drive_read") and keys == {"error", "file"})
            or (
                toolkit == "notion"
                and result.get("success") is False
                and keys in ({"error", "success"}, {"error", "message", "success"})
            )
            or (
                tool == ("spotify", "spotify_play")
                and keys == {"error", "reason"}
                and result["reason"] == "NO_ACTIVE_DEVICE"
            )
        )
    match toolkit:
        case "shopify":
            # GraphQL errors can be a list of provider objects rather than one message.
            return keys == {"error"} and isinstance(error, list) and bool(error)
        case "spotify":
            return (
                keys == {"error"}
                and isinstance(error, dict)
                and isinstance(error.get("message"), str)
                and isinstance(error.get("status"), int)
            ) or (name == "spotify_playlist_write" and isinstance(result.get("track_add_error"), (str, dict)))
        case "tinyfish":
            # Every fetched URL failed; a partial batch still counts as success.
            errors = result.get("errors")
            return result.get("pages") == [] and isinstance(errors, list) and bool(errors)
        case _:
            return False


def native_tool_reported_error(
    tool: tuple[str | None, str],
    result: object,
    *,
    is_builtin: bool,
    registered_toolkit: str | None = None,
    failure_type: type[str] | None = None,
) -> bool:
    """Recognize native failure contracts without interpreting arbitrary plugin output."""
    toolkit, name = tool
    if not is_builtin or toolkit is None:
        return False
    if failure_type is not None:
        return isinstance(result, failure_type)
    if isinstance(result, str):
        if _native_text_error((toolkit, name), result):
            return True
        if toolkit not in _JSON_ERROR_TOOLKITS or not result.lstrip().startswith("{"):
            return False
        with suppress(ValueError, RecursionError):
            result = json.loads(result)
    return isinstance(result, dict) and (
        _native_status_error(toolkit, result, registered_toolkit) or _native_error_object((toolkit, name), result)
    )


@dataclass(frozen=True, slots=True)
class ToolActivityOutcome:
    """Fixed audit summary and optional status evidence for a non-completion."""

    summary: str
    raw_status: str | None = None


_GUI_TOOLS = {
    ("desktop", "desktop_read"),
    ("desktop", "desktop_control"),
    ("browser", "browser_read"),
    ("browser", "browser_control"),
}
_GUI_EFFECT_SUMMARIES = {
    "partial": "Tool call partially completed",
    "unknown": "Tool action outcome unknown",
    "not_sent": "Tool action not sent",
}


def gui_tool_outcome(tool: tuple[str | None, str], result: object) -> ToolActivityOutcome | None:
    """Recognize outcome evidence only in canonical, unmodified GUI receipts."""
    if tool not in _GUI_TOOLS or not isinstance(result, str) or not result.lstrip().startswith("{"):
        return None
    with suppress(ValueError, RecursionError):
        result = json.loads(result)
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    desktop = tool[0] == "desktop"
    batch = tool == ("browser", "browser_control") and result.get("action") == "act" and result.get("kind") == "batch"
    # Paired browser transport errors carry request_id even when the failed request was only a capability probe.
    trusted = (
        result.get("tool") == "desktop" and status in ("ok", "partial", "error")
        if desktop
        else batch or (isinstance(result.get("computer"), dict) and "request_id" not in result)
    )
    if not trusted:
        return None
    evidence = result
    if desktop and status != "error":
        observed = result.get("result")
        evidence = observed if result.get("action") != "request_status" and isinstance(observed, dict) else {}
    effect = evidence.get("action_outcome")
    raw_status = effect if isinstance(effect, str) and effect in _GUI_EFFECT_SUMMARIES else None
    if evidence.get("interrupted_by_user") is True:
        return ToolActivityOutcome("Tool call interrupted by user", raw_status or "interrupted")
    completed, total = result.get("completedSteps"), result.get("totalSteps")
    short_batch = batch and status == "ok" and type(completed) is int and type(total) is int and 0 <= completed < total
    if raw_status is None and ((desktop and status == "partial") or short_batch):
        raw_status = "partial"
    if raw_status is not None:
        return ToolActivityOutcome(_GUI_EFFECT_SUMMARIES[raw_status], raw_status)
    return ToolActivityOutcome("Tool call failed") if batch and status == "error" else None


def category_for(source: SourceKind, tool_name: str | None, tool_action: str | None = None) -> ActionCategory:
    """Classify a primary execution boundary into one of the five public categories."""
    match source:
        case "tool":
            actions = _EXTERNAL_WRITE_ACTIONS.get(tool_name) if tool_name is not None else None
            is_write = tool_name in _EXTERNAL_WRITES or (actions is not None and tool_action in actions)
            return "external_write" if is_write else "tool_call"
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
