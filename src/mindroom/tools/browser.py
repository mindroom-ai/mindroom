"""OpenClaw-style browser tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.browser.call_limit import BROWSER_FUNCTION_NAMES
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.browser import BrowserTools

__all__ = ["browser_tools"]


@register_tool_with_metadata(
    name="browser",
    display_name="Browser",
    description=(
        "Drive a live Chromium browser: open URLs or local HTML, inspect element snapshots, "
        "click/type/fill forms, capture screenshots/PDFs, upload files (or target='desktop' to observe or open tabs in the user's browser)"
    ),
    category=ToolCategory.RESEARCH,
    file_access=ToolFileAccess.AGENT,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="FaChrome",
    icon_color="text-orange-500",
    dependencies=["playwright"],
    docs_url="https://docs.mindroom.chat/tools/web-scraping-and-browser/#browser",
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.CREDENTIALS_MANAGER,
        ToolManagedInitArg.WORKER_TARGET,
        ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT,
        ToolManagedInitArg.FILE_ACCESS,
        ToolManagedInitArg.AGENT_STATE_ROOT,
    ),
    config_fields=[
        ConfigField(
            name="output_dir",
            label="Output Directory",
            type="text",
            required=False,
            description=(
                "Optional host target directory for browser screenshots, PDFs, and downloads. "
                "Defaults to the browser/ directory in the agent's state root, which is requester-scoped for "
                "private agents. "
                "The desktop target instead uses its local storage path's desktop-browser/ directory."
            ),
        ),
        bool_config_field(
            "allow_private_networks",
            "Allow Private Networks",
            default=False,
            description="Allow browser navigation and page subresources to reach trusted private, local, or loopback "
            "network addresses. Cloud metadata and link-local addresses stay blocked.",
        ),
        ConfigField(
            name="default_target",
            label="Default Browser Target",
            type="select",
            required=False,
            default="host",
            options=[
                {"label": "MindRoom host profile", "value": "host"},
                {"label": "Matrix desktop profile", "value": "desktop"},
            ],
            description=(
                "Use host for MindRoom's managed Playwright profile or desktop for the Playwright extension "
                "installed in the user's existing local browser profile."
            ),
        ),
        ConfigField(
            name="device_user_id",
            label="Desktop Matrix User ID",
            type="text",
            required=False,
            description="Standalone desktop pin only: Matrix account used by the local bridge. Self-service pairs use the Desktop roster.",
        ),
        ConfigField(
            name="device_id",
            label="Desktop Matrix Device ID",
            type="text",
            required=False,
            description="Standalone desktop pin only: exact device ID printed by 'mindroom desktop login'.",
        ),
        ConfigField(
            name="device_ed25519",
            label="Desktop Device Fingerprint",
            type="text",
            required=False,
            description="Standalone desktop pin only: exact Ed25519 fingerprint of the local bridge device.",
        ),
        ConfigField(
            name="timeout_seconds",
            label="Desktop Browser Timeout Seconds",
            type="number",
            required=False,
            default=90,
            description="Matrix and local Playwright MCP timeout from 1 to 120 seconds.",
        ),
    ],
    function_names=BROWSER_FUNCTION_NAMES,
    action_scoped_grants=BROWSER_FUNCTION_NAMES,
)
def browser_tools() -> type[BrowserTools]:
    """Return Browser tools with OpenClaw-style action routing."""
    from mindroom.custom_tools.browser import BrowserTools

    return BrowserTools
