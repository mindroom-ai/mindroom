"""Wikipedia tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus, bool_config_field
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.wikipedia import WikipediaTools

__all__ = ["wikipedia_tools"]


@register_tool_with_metadata(
    name="wikipedia",
    file_access=ToolFileAccess.NONE,
    display_name="Wikipedia",
    description="Search and retrieve information from Wikipedia",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="SiWikipedia",
    icon_color="text-gray-700",
    config_fields=[
        bool_config_field("auto_suggest", "Auto Suggest"),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["wikipedia"],
    docs_url="https://docs.mindroom.chat/tools/research-sources/#wikipedia",
    function_names=("wikipedia_search",),
)
def wikipedia_tools() -> type[WikipediaTools]:
    """Return Wikipedia tools for searching and retrieving information."""
    from mindroom.custom_tools.wikipedia import WikipediaTools

    return WikipediaTools
