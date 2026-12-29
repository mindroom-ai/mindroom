"""Shared JSON payload helpers for custom tools."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mindroom.tool_system.context_scope import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["custom_tool_payload", "tool_context_or_error"]


def custom_tool_payload(
    tool_name: str,
    status: str,
    sort_keys: bool = True,
    compact: bool = False,
    /,
    **fields: object,
) -> str:
    """Build the JSON payload returned by custom tools."""
    payload: dict[str, object] = {"status": status, "tool": tool_name}
    payload.update(fields)
    if compact:
        return json.dumps(payload, sort_keys=sort_keys, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(payload, sort_keys=sort_keys)


def tool_context_or_error(
    payload: Callable[..., str],
    label: str,
    /,
    **fields: object,
) -> ToolRuntimeContext | str:
    """Return the live tool runtime context, or the tool's error ``payload`` saying it is unavailable."""
    context = get_tool_runtime_context()
    if context is not None:
        return context
    return payload("error", **fields, message=f"{label} tool context is unavailable in this runtime path.")
