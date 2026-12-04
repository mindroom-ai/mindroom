"""Matrix API tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.matrix_api import MatrixApiTools

__all__ = ["matrix_api_tools"]


@register_tool_with_metadata(
    name="matrix_api",
    file_access=ToolFileAccess.NONE,
    display_name="Matrix API",
    description="Low-level Matrix event, state, and room search operations (send_event, get_state, put_state, redact, get_event, search)",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_room_context=True,
    icon="MessageSquare",
    icon_color="text-emerald-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_api",
    helper_text=(
        "Search uses `matrix_api_read(action='search', ...)` with required `search_term`. "
        "`room_id` defaults to the current room. "
        "If `keys` is omitted, all supported keys "
        "(['content.body', 'content.name', 'content.topic']) are searched via the server default. "
        "Pass `keys=[...]` to narrow, and when supplied they must only use those values. "
        "`order_by` is `rank` or `recent`; `limit` must be 1-50; `filter.rooms` must be omitted "
        "or contain only that room; `filter.limit` is not supported because the top-level `limit` "
        "parameter is authoritative; `next_batch` is sent as the Matrix search query parameter; "
        "and optional `event_context` is passed through. Responses return `{count, next_batch, "
        "results}` where each result contains only `rank`, `event_id`, `room_id`, `sender`, "
        "`origin_server_ts`, `type`, `snippet`, and optional `context` (including `profile_info` "
        "when `event_context.include_profile` is requested). Full event `content` is intentionally "
        "omitted; use `get_event` when needed."
    ),
    function_names=("matrix_api_read", "matrix_api_write"),
    action_scoped_grants=("matrix_api_read", "matrix_api_write"),
)
def matrix_api_tools() -> type[MatrixApiTools]:
    """Return low-level Matrix API tools."""
    from mindroom.custom_tools.matrix_api import MatrixApiTools

    return MatrixApiTools
