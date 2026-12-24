"""TinyFish tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.tinyfish import TinyFishTools

__all__ = ["tinyfish_tools"]


@register_tool_with_metadata(
    name="tinyfish",
    file_access=ToolFileAccess.NONE,
    display_name="TinyFish",
    description="Web search with TinySearch and page reading with TinyFetch",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaSearch",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("TINYFISH_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="location",
            label="Location",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="language",
            label="Language",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="max_content_length",
            label="Max Content Length",
            type="number",
            required=False,
            default=20000,
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=60,
        ),
        bool_config_field("enable_search", "Enable Search"),
        bool_config_field("enable_fetch", "Enable Fetch"),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["httpx"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#tinyfish",
    function_names=("tinyfish",),
    action_scoped_grants=("tinyfish",),
    function_action_toggles={"tinyfish": ("enable_search", "enable_fetch")},
)
def tinyfish_tools() -> type[TinyFishTools]:
    """Return TinyFish tools for web search and page reading."""
    from mindroom.custom_tools.tinyfish import TinyFishTools

    return TinyFishTools
