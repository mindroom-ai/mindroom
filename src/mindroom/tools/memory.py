"""Memory tool metadata registration.

Registers the ``memory`` tool in the metadata registry.
The actual toolkit (``mindroom.custom_tools.memory.MemoryTools``) requires
agent context and is built in ``build_agent_toolkit()``, so it
has no generic factory.
"""

from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.registration import register_builtin_tool_metadata

__all__ = []

register_builtin_tool_metadata(
    ToolMetadata(
        name="memory",
        file_access=ToolFileAccess.NONE,
        display_name="Agent Memory",
        description="Persist, semantically search, update, and delete long-term memories across conversations",
        docs_url="https://docs.mindroom.chat/memory/#memory",
        category=ToolCategory.PRODUCTIVITY,
        icon="Brain",
        icon_color="text-violet-500",
        config_fields=[],
        dependencies=[],
        function_names=("memory",),
    ),
)
