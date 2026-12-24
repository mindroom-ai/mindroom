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


def mark_message_cache_rungs(
    messages: list[Any],
    cache_control: dict[str, str],
    rung_budget: int,
    *,
    before_turn: int | None = None,
) -> list[Any]:
    """Return a copy of the messages with the newest cacheable block of up to ``rung_budget`` trailing messages marked.

    At most one block per message is marked, scanning from the end of the request, so consecutive requests in a tool
    loop always share the previous request's newest boundary. A block that already carries a marker occupies a rung.
    With two rungs, prefer one before the anchor turn when both sides can be marked. The input is never mutated.
    """
    if before_turn is not None and rung_budget == MESSAGE_RUNG_COUNT:
        before, after = messages[:before_turn], messages[before_turn:]
        newest = mark_message_cache_rungs(after, cache_control, 1)
        if newest != after and (earlier := mark_message_cache_rungs(before, cache_control, 1)) != before:
            return [*earlier, *newest]
    marked_messages = list(messages)
    rungs_occupied = 0
    for message_index in range(len(marked_messages) - 1, -1, -1):
        if rungs_occupied >= rung_budget:
            break
        message_dict = as_dict(marked_messages[message_index])
        content = message_dict.get("content") if message_dict is not None else None
        if message_dict is None or not isinstance(content, list):
            continue
        for block_index in range(len(content) - 1, -1, -1):
            block = content[block_index]
            if has_cache_marker(block):
                rungs_occupied += 1
                break
            if not _is_markable_block(block):
                continue
            marked_content = list(content)
            marked_content[block_index] = {**block, "cache_control": dict(cache_control)}
            marked_messages[message_index] = {**message_dict, "content": marked_content}
            rungs_occupied += 1
            break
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
