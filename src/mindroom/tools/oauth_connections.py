"""OAuth connection management tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.oauth_connections import OAuthConnectionTools

__all__ = ["oauth_connections_tools"]


@register_tool_with_metadata(
    name="oauth_connections",
    file_access=ToolFileAccess.NONE,
    display_name="OAuth Connections",
    description="Get a confirmation link to reset an account connection for this agent",
    docs_url="https://docs.mindroom.chat/oauth-framework/#oauth_connections",
    category=ToolCategory.INTEGRATIONS,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_primary_runtime=True,
    icon="Unplug",
    icon_color="text-amber-500",
    config_fields=[],
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS, ToolManagedInitArg.WORKER_TARGET),
    function_names=("reset_oauth_connection",),
    requires_room_context=True,
)
def oauth_connections_tools() -> type[OAuthConnectionTools]:
    """Return narrow OAuth connection management tools."""
    from mindroom.custom_tools.oauth_connections import OAuthConnectionTools

    return OAuthConnectionTools
