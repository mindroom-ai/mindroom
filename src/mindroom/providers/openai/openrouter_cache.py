"""Apply the Claude prompt-cache ladder to OpenRouter Chat Completions requests.

OpenRouter forwards ``cache_control`` markers on content parts and function tools to Anthropic-family upstreams,
which cache only up to explicit breakpoints, so only model ids routed to Anthropic are marked. Placement follows
:mod:`mindroom.providers.cache_ladder`: the stable system prompt (the first system message), two cacheable message
boundaries, and the last tool, with one TTL and at most four markers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.providers.cache_ladder import (
    MESSAGE_RUNG_COUNT,
    cache_breakpoints,
    has_cache_marker,
    mark_last_tool,
    mark_message_cache_rungs,
    prompt_cache_control,
)
from mindroom.providers.names import is_openrouter_anthropic_model
from mindroom.providers.wire_options import merge_body_layers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.provider import ModelRequest

__all__ = [
    "openrouter_prompt_cache_control",
    "request_kwargs_with_prompt_cache",
    "takes_automatic_markers",
]

_SYSTEM_ROLES = frozenset({"system", "developer"})
# Roles whose non-empty string content is sent as a text part on the automatic cache path.
_TEXT_PART_ROLES = frozenset({"user", "assistant", "tool"})


def openrouter_prompt_cache_control(
    model_id: str,
    *,
    cache_system_prompt: bool,
    extended_cache_time: bool,
) -> dict[str, str] | None:
    """Return the breakpoint marker for an Anthropic-routed model, or None when caching does not apply."""
    if not cache_system_prompt or not is_openrouter_anthropic_model(model_id):
        return None
    return prompt_cache_control(extended_cache_time=extended_cache_time)


def _with_marked_system_prompt(
    message: dict[str, Any],
    system: Sequence[str],
    cache_control: dict[str, str],
) -> dict[str, Any]:
    """Send the joined system prompt as one text part per system text, marking the first, the stable prefix.

    The turn's context follows in its own part, so it can change without invalidating the prefix.
    """
    if not isinstance(message.get("content"), str) or not system:
        return message
    marker = {"cache_control": dict(cache_control)}
    parts = [{"type": "text", "text": text, **(marker if index == 0 else {})} for index, text in enumerate(system)]
    return {**message, "content": parts}


def _with_text_part_content(message: dict[str, Any]) -> dict[str, Any]:
    """Use text parts so a message's wire form never depends on where cache markers sit."""
    content = message.get("content")
    if message.get("role") not in _TEXT_PART_ROLES or not isinstance(content, str) or not content:
        return message
    return {**message, "content": [{"type": "text", "text": content}]}


def takes_automatic_markers(request_kwargs: dict[str, Any]) -> bool:
    """Return whether Chat Completions kwargs take the automatic markers: they have messages and author no marker.

    A request-level, tool, or content-part marker in the effective SDK body turns automatic placement off.
    """
    body = merge_body_layers(request_kwargs, request_kwargs.get("extra_body"))
    return (
        isinstance(request_kwargs.get("messages"), list)
        and not has_cache_marker(body)
        and not any(cache_breakpoints(messages=body.get("messages"), tools=body.get("tools")))
    )


def request_kwargs_with_prompt_cache(
    request_kwargs: dict[str, Any],
    cache_control: dict[str, str],
    system: Sequence[str],
    request: ModelRequest,
) -> dict[str, Any]:
    """Return Chat Completions kwargs with Claude ladder breakpoints; ``system`` holds the request's system texts.

    A request that does not take the automatic markers (``takes_automatic_markers``) is left untouched, so they never
    exceed the limit or mix TTLs with authored ones. Otherwise the system prompt, conversation rungs, and last tool
    take markers in that order, at most four.
    """
    if not takes_automatic_markers(request_kwargs):
        return request_kwargs
    messages = request_kwargs["messages"]
    # One system marker, the message rungs, and one tool marker always fit the four-marker limit.
    prepared = messages.copy()
    system_count = 0
    while system_count < len(prepared) and prepared[system_count].get("role") in _SYSTEM_ROLES:
        system_count += 1
    if system_count:
        prepared[0] = _with_marked_system_prompt(prepared[0], system, cache_control)

    # Keep the text-part form even after a marker moves so the cached prefix stays byte-identical.
    candidates = [_with_text_part_content(message) for message in prepared[system_count:]]
    anchor = None
    if (answer_id := request.cache_anchor_id) is not None:
        answers = [message.id for message in request.messages if message.role == "assistant"]
        wire = [index for index, turn in enumerate(candidates) if turn["role"] == "assistant"]
        if len(answers) == len(wire) and answer_id in answers:
            index = wire[answers.index(answer_id)]
            anchor = index if candidates[index].get("content") or candidates[index].get("tool_calls") else None
    prepared[system_count:] = mark_message_cache_rungs(
        candidates,
        cache_control,
        MESSAGE_RUNG_COUNT,
        before_turn=anchor,
    )
    prepared_kwargs = {**request_kwargs, "messages": prepared}

    marked_tools, tools_marked = mark_last_tool(request_kwargs.get("tools"), cache_control)
    if tools_marked:
        prepared_kwargs["tools"] = marked_tools
    return prepared_kwargs
