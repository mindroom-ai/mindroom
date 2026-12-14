"""ArXiv tool configuration."""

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
    from mindroom.custom_tools.arxiv import ArxivTools

__all__ = ["arxiv_tools"]


@register_tool_with_metadata(
    name="arxiv",
    file_access=ToolFileAccess.NONE,
    display_name="ArXiv",
    description="Search and read academic papers from ArXiv",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="SiArxiv",
    icon_color="text-red-600",  # ArXiv red
    config_fields=[
        bool_config_field("enable_search_arxiv", "Enable Search Arxiv"),
        bool_config_field("enable_read_arxiv_papers", "Enable Read Arxiv Papers"),
        bool_config_field("all", "All", default=False),
        ConfigField(
            name="download_dir",
            label="Download Dir",
            type="text",
            required=False,
            default=None,
        ),
    ],
    dependencies=["arxiv", "pypdf"],
    docs_url="https://docs.mindroom.chat/tools/research-sources/#arxiv",
    function_names=("arxiv_read_papers", "arxiv_search"),
)
def arxiv_tools() -> type[ArxivTools]:
    """Return ArXiv tools for academic paper research."""
    from mindroom.custom_tools.arxiv import ArxivTools

    return ArxivTools
