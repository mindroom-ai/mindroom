"""Google Scholar tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import ConfigField, SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.google_scholar import GoogleScholarTools

__all__ = ["google_scholar_tools"]


@register_tool_with_metadata(
    name="google_scholar",
    file_access=ToolFileAccess.NONE,
    display_name="Google Scholar",
    description="Find academic papers and publications on Google Scholar",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="SiGooglescholar",
    icon_color="text-blue-500",  # Google Scholar blue
    config_fields=[
        ConfigField(
            name="max_results",
            label="Max Results",
            type="number",
            required=False,
            default=5,
        ),
    ],
    dependencies=["scholarly"],
    docs_url="https://docs.mindroom.chat/tools/research-sources/#google_scholar",
    function_names=("google_scholar_search",),
)
def google_scholar_tools() -> type[GoogleScholarTools]:
    """Return Google Scholar tools for academic publication search."""
    from mindroom.custom_tools.google_scholar import GoogleScholarTools

    return GoogleScholarTools
