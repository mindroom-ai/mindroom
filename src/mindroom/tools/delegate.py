"""Delegate tool metadata registration.

Registers the ``delegate`` tool in the metadata registry.
The actual toolkit (``mindroom.custom_tools.delegate.DelegateTools``) requires
agent context and is built in ``build_agent_toolkit()``, so it
has no generic factory.
"""

from mindroom.delegation.state import DELEGATE_TOOLKIT_FUNCTIONS
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.registration import register_builtin_tool_metadata

__all__ = []

register_builtin_tool_metadata(
    ToolMetadata(
        name="delegate",
        file_access=ToolFileAccess.NONE,
        display_name="Subagents",
        description="Start, steer, and continue allowed subagents",
        docs_url="https://docs.mindroom.chat/tools/agent-orchestration/#delegate",
        category=ToolCategory.PRODUCTIVITY,
        icon="Users",
        icon_color="text-blue-500",
        config_fields=[],
        dependencies=[],
        function_names=DELEGATE_TOOLKIT_FUNCTIONS,
    ),
)
