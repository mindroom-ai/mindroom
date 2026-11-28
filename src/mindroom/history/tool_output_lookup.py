"""Bind lookup of pruned inline tool output to one stored conversation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.history.tool_pruning import SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS, is_inline_prunable_tool_output
from mindroom.session_storage.types import ConversationSession

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.run_storage import RunStorage


@dataclass(frozen=True, slots=True)
class PrunedToolOutputLookupResult:
    """The outcome of a lookup, with the original result text and metadata on success."""

    status: Literal["ok", "not_found", "ambiguous"]
    content: str = ""
    tool_name: str | None = None
    tool_call_error: bool = False


type ToolOutputReader = Callable[[str, str | None], Awaitable[PrunedToolOutputLookupResult]]


def bind_tool_output_reader(storage: RunStorage | None) -> ToolOutputReader | None:
    """Capture the run's storage identity without creating a session row or retaining its replay."""
    if storage is None or storage.store is None or storage.scope is None:
        return None
    if not isinstance(storage.session, ConversationSession):
        return None
    store, session_id, scope = storage.store, storage.session.session_id, storage.scope

    async def read(tool_call_id: str, message_id: str | None) -> PrunedToolOutputLookupResult:
        status, message = await asyncio.to_thread(
            store.find_pruned_tool_output,
            session_id,
            scope,
            tool_call_id,
            message_id=message_id,
            supported_versions=SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS,
        )
        if message is None:
            return PrunedToolOutputLookupResult(status)
        if not is_inline_prunable_tool_output(message):
            return PrunedToolOutputLookupResult("not_found")
        return PrunedToolOutputLookupResult(
            "ok",
            content=message.get_content_string(),
            tool_name=message.tool_name,
            tool_call_error=bool(message.tool_call_error),
        )

    return read


__all__ = ["PrunedToolOutputLookupResult", "ToolOutputReader", "bind_tool_output_reader"]
