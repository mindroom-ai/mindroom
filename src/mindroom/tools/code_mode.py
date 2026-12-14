"""Code Mode toolkit registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.registration import register_builtin_tool_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.code_mode import CodeModeTools

__all__ = []


def _code_mode_tools() -> type[CodeModeTools]:
    """Return the native Code Mode toolkit."""
    from mindroom.custom_tools.code_mode import CodeModeTools

    return CodeModeTools


register_builtin_tool_metadata(
    ToolMetadata(
        name="code_mode",
        display_name="Code Mode",
        description="Compose the agent's available tools in sandboxed Python (Monty) and return only selected results",
        category=ToolCategory.DEVELOPMENT,
        file_access=ToolFileAccess.NONE,
        requires_primary_runtime=True,
        requires_conversation=True,
        requires_native_run=True,
        icon="FaCode",
        icon_color="text-emerald-500",
        dependencies=["pydantic-monty"],
        docs_url="https://docs.mindroom.chat/tools/execution-and-coding/#code_mode",
        function_names=("code_mode",),
        action_scoped_grants=("code_mode",),
        supports_toolkit_filters=True,
        factory=_code_mode_tools,
    ),
)
