"""The Claude prompt-cache ladder: breakpoint markers, message rungs, and the tools marker.

Anthropic prompt caching reuses the request prefix (tools, system, messages) up to explicit ``cache_control``
breakpoints, and only probes the last twenty or so blocks before each one. The ladder marks the newest
cacheable content block, one earlier fallback boundary, and the last tool definition; a Claude assistant block
rebuilt from a message's fields is never cacheable (``RebuiltBlock``). Each route also marks its
stable system prompt, the request's first system message (``agent_loop.prompt``), all under one TTL, within the API
limit of four markers.

The Claude adapter (``providers/anthropic/prompt_cache.py``) and the OpenRouter Claude ladder
(``providers/openai/openrouter_cache.py``) compose these primitives, so neither provider family depends on the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.llm.messages import is_transient_context
from mindroom.providers.claude_wire_blocks import TOOL_SEARCH_TOOL_TYPE, RebuiltBlock, as_dict

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "MAX_CACHE_MARKERS",
    "MESSAGE_RUNG_COUNT",
    "cache_breakpoints",
    "has_cache_marker",
    "mark_last_tool",
    "mark_message_cache_rungs",
    "prompt_cache_control",
]

# The Anthropic API allows at most four cache_control markers per request.
MAX_CACHE_MARKERS = 4
# Newest cacheable block plus one fallback boundary in an earlier message.
MESSAGE_RUNG_COUNT = 2
_MARKABLE_BLOCK_TYPES = frozenset({"text", "tool_result", "document", "image"})


def prompt_cache_control(*, extended_cache_time: bool) -> dict[str, str]:
    """Return the cache_control payload for one breakpoint marker."""
    cache_control: dict[str, str] = {"type": "ephemeral"}
    if extended_cache_time:
        cache_control["ttl"] = "1h"
    return cache_control


def has_cache_marker(block: object) -> bool:
    """Return whether a wire-format block or tool already carries a ``cache_control`` marker."""
    block_dict = as_dict(block)
    return block_dict is not None and block_dict.get("cache_control") is not None


def _content_breakpoints(content: object) -> Iterator[dict[str, Any]]:
    if not isinstance(content, (list, tuple)):
        return
    for item in content:
        if (block := as_dict(item)) is None:
            continue
        if has_cache_marker(block):
            yield block
        # Only follow wire-format containers; tool inputs and other structured data are opaque.
        match block.get("type"):
            case "tool_result" | "search_result" | "mcp_tool_result":
                yield from _content_breakpoints(block.get("content"))
            case "document" if (source := as_dict(block.get("source"))) is not None and source.get("type") == "content":
                yield from _content_breakpoints(source.get("content"))


def cache_breakpoints(*, messages: object, tools: object = None, system: object = None) -> Iterator[dict[str, Any]]:
    """Yield marked wire tools and content blocks, not keys in tool schemas, inputs or other data."""
    if isinstance(tools, (list, tuple)):
        for tool in tools:
            if (definition := as_dict(tool)) is not None and has_cache_marker(definition):
                yield definition
    yield from _content_breakpoints(system)
    if isinstance(messages, (list, tuple)):
        for item in messages:
            if (message := as_dict(item)) is not None:
                yield from _content_breakpoints(message.get("content"))


def _is_markable_block(block: object) -> bool:
    """Return whether a wire-format content block may carry cache_control.

    A Claude block rebuilt from a message's fields (``RebuiltBlock``) never does, and neither does content that is
    not a block dict, such as a stored tool result's non-block list item on the Chat wire.
    """
    block_dict = as_dict(block)
    if block_dict is None or isinstance(block_dict, RebuiltBlock):
        return False
    block_type = block_dict.get("type")
    if block_type not in _MARKABLE_BLOCK_TYPES:
        return False
    if block_type == "text":
        return bool(block_dict.get("text")) and not is_transient_context(block_dict.get("text"))
    if block_type == "tool_result":
        return bool(block_dict.get("content"))
    return True


def _message_rungs(messages: list[Any], end: int) -> Iterator[tuple[int, int]]:
    for index in range(end - 1, -1, -1):
        message = as_dict(messages[index])
        content = message.get("content") if message is not None else None
        if not isinstance(content, list):
            continue
        for block_index in range(len(content) - 1, -1, -1):
            block = content[block_index]
            if has_cache_marker(block) or _is_markable_block(block):
                yield index, block_index
                break


def mark_message_cache_rungs(
    messages: list[Any],
    cache_control: dict[str, str],
    rung_budget: int,
    *,
    before_turn: int | None = None,
) -> list[Any]:
    """Mark the newest cacheable block, and favor a second rung before the stated turn when one fits.

    At most one block per message is marked. A block that already carries a marker occupies a rung.
    The input structure is never mutated.
    """
    marked_messages = list(messages)
    rungs = _message_rungs(messages, len(messages))
    for rung in range(rung_budget):
        if (position := next(rungs, None)) is None:
            break
        index, block_index = position
        if rung == 1 and before_turn is not None and index >= before_turn:
            index, block_index = next(_message_rungs(messages, before_turn), position)
        message = messages[index]
        content = list(message["content"])
        if not has_cache_marker(content[block_index]):
            content[block_index] = {**content[block_index], "cache_control": dict(cache_control)}
            marked_messages[index] = {**message, "content": content}
    return marked_messages


def mark_last_tool(tools: object, cache_control: dict[str, str]) -> tuple[object, int]:
    """Mark the last non-deferred tool so the tools prefix caches independently.

    Deferred tools may not carry ``cache_control`` (the API returns a 400) and sort after all non-deferred
    tools, so the marker position is byte-stable. The injected search tool is never marked either (whether the
    API accepts a marker on that server-tool type is unverified), so an all-deferred tool surface sends no tools
    marker; the tools prefix still caches under the system-prompt breakpoint because tools render ahead of system.
    """
    if not isinstance(tools, list) or not tools:
        return tools, 0
    for tool_index in range(len(tools) - 1, -1, -1):
        tool_dict = as_dict(tools[tool_index])
        if tool_dict is not None and (
            tool_dict.get("defer_loading") is True or tool_dict.get("type") == TOOL_SEARCH_TOOL_TYPE
        ):
            continue
        if tool_dict is None or has_cache_marker(tool_dict):
            return tools, 0
        marked_tools = list(tools)
        marked_tools[tool_index] = {**tool_dict, "cache_control": dict(cache_control)}
        return marked_tools, 1
    return tools, 0
