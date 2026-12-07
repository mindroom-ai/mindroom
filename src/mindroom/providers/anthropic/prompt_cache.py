"""The wire-level request preparation of one Claude request: history repairs, deferred tools, and cache breakpoints.

The cache breakpoints come from the ladder primitives in ``providers/cache_ladder.py``, which the OpenRouter
Claude ladder shares. The repairs run on every request, cached or not, because they depend on the request itself:
the tools it offers, its tool-result order, and the inline media it carries. ``claude_loaded_tool_names`` reads
which deferred tools earlier tool searches loaded, whose definitions the route's request sizing counts as sent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.model_defaults import ANTHROPIC_OPENROUTER_BASE_URL
from mindroom.providers.anthropic.repairs import (
    BEDROCK_MAX_INLINE_MEDIA_BYTES,
    MAX_INLINE_IMAGE_BYTES,
    MAX_INLINE_MEDIA_BYTES,
    PARTNER_MAX_INLINE_IMAGE_BYTES,
    with_leading_tool_results,
    with_supported_inline_media,
    without_unavailable_tool_references,
)
from mindroom.providers.anthropic.stored_turns import replayed_blocks
from mindroom.providers.cache_ladder import (
    MAX_CACHE_MARKERS,
    MESSAGE_RUNG_COUNT,
    has_cache_marker,
    mark_last_tool,
    mark_message_cache_rungs,
    prompt_cache_control,
)
from mindroom.providers.claude_wire_blocks import (
    TOOL_SEARCH_RESULT_BLOCK_TYPE,
    TOOL_SEARCH_TOOL_NAME,
    TOOL_SEARCH_TOOL_TYPE,
    as_dict,
)
from mindroom.providers.model_families import parse_claude_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ToolChoice
    from mindroom.providers.anthropic.settings import ClaudeRouteKind

__all__ = ["claude_loaded_tool_names", "native_tool_search_supported", "prepare_request_body"]

_NATIVE_TOOL_SEARCH_ROUTES: frozenset[ClaudeRouteKind] = frozenset({"anthropic", "vertexai_claude"})


_TOOL_SEARCH_LEGACY_RELEASES = frozenset({("opus", (4, 0)), ("opus", (4, 1)), ("sonnet", (4, 0))})


def native_tool_search_supported(route: ClaudeRouteKind, model_id: str) -> bool:
    """Return whether one Claude route and model support server-side tool search.

    Every Claude model since Opus 4.5 / Sonnet 4.5 / Haiku 4.5 supports the search tool, so gating denylists
    the closed pre-4.5 set and new model releases take the native path without a code change.
    """
    if route not in _NATIVE_TOOL_SEARCH_ROUTES:
        return False
    model = parse_claude_model(model_id)
    return not (
        model is not None
        and model.version is not None
        and (model.version[0] in {2, 3} or (model.tier, model.version) in _TOOL_SEARCH_LEGACY_RELEASES)
    )


def claude_loaded_tool_names(messages: Sequence[Message]) -> frozenset[str]:
    """Return the tool names whose definitions tool searches in these messages loaded into Claude's context."""
    names: set[str] = set()
    for message in messages:
        for block in replayed_blocks(message) if message.role == "assistant" else ():
            content = as_dict(block.get("content"))
            if block.get("type") != TOOL_SEARCH_RESULT_BLOCK_TYPE or content is None:
                continue
            references = content.get("tool_references")
            for reference in references if isinstance(references, list) else ():
                reference_dict = as_dict(reference)
                if reference_dict is not None and isinstance(name := reference_dict.get("tool_name"), str):
                    names.add(name)
    return frozenset(names)


def _count_cache_markers(body: dict[str, Any]) -> int:
    """Count the ``cache_control`` markers the body already carries."""
    count = sum(1 for block in body.get("system") or [] if has_cache_marker(block))
    count += sum(1 for tool in body.get("tools") or [] if has_cache_marker(tool))
    count += sum(1 for message in body["messages"] for block in message["content"] if has_cache_marker(block))
    return count


def _with_prompt_cache_ladder(
    body: dict[str, Any],
    cache_control: dict[str, str],
    *,
    max_markers: int,
) -> dict[str, Any]:
    """Add the message rungs, then the tools marker, within the API's marker budget."""
    marker_budget = max_markers - _count_cache_markers(body)
    if marker_budget <= 0:
        return body
    prepared = dict(body)
    prepared["messages"] = mark_message_cache_rungs(
        body["messages"],
        cache_control,
        min(MESSAGE_RUNG_COUNT, marker_budget),
    )
    if _count_cache_markers(prepared) < max_markers:
        marked_tools, tools_marked = mark_last_tool(prepared.get("tools"), cache_control)
        if tools_marked:
            prepared["tools"] = marked_tools
    return prepared


def _with_system_prompt(
    body: dict[str, Any],
    system: Sequence[str],
    cache_control: dict[str, str] | None,
) -> dict[str, Any]:
    """Send each of the conversation's system texts as its own block, the first marked when the model caches its prompt.

    The first system text is the stable prefix (``agent_loop.prompt``), so the turn's context that follows can change
    without invalidating it. Without system text, a ``system`` the raw request overrides set goes as authored.
    """
    if not system:
        return body
    marker = {} if cache_control is None else {"cache_control": dict(cache_control)}
    return {
        **body,
        "system": [
            {"text": text, "type": "text", **(marker if index == 0 else {})} for index, text in enumerate(system)
        ],
    }


def _with_deferred_tool_search(body: dict[str, Any], deferred_tool_names: frozenset[str]) -> dict[str, Any]:
    """Tag deferred tools with ``defer_loading`` and put the server-side regex search tool first.

    Every deferred definition still ships; the API keeps deferred schemas out of the rendered prompt prefix and
    expands them when the model searches. The array order is deterministic (search tool, the other tools, then
    the deferred tools sorted by name) so the cached prefix stays byte-stable. A deferred tool may not carry a
    cache marker, which is why the ladder's tools marker targets the last non-deferred tool.
    """
    tools = body.get("tools")
    if not deferred_tool_names or not isinstance(tools, list):
        return body
    kept: list[Any] = []
    deferred: list[dict[str, Any]] = []
    for tool in tools:
        tool_dict = as_dict(tool)
        if tool_dict is not None and tool_dict.get("name") in deferred_tool_names:
            deferred.append(
                {key: value for key, value in tool_dict.items() if key != "cache_control"} | {"defer_loading": True},
            )
        else:
            kept.append(tool)
    if not deferred:
        return body
    deferred.sort(key=lambda tool: str(tool.get("name")))
    return {**body, "tools": [{"type": TOOL_SEARCH_TOOL_TYPE, "name": TOOL_SEARCH_TOOL_NAME}, *kept, *deferred]}


def _with_tool_choice(body: dict[str, Any], tool_choice: ToolChoice | None) -> dict[str, Any]:
    """Turn tool selection off for a ``"none"`` request that offers tools; the API rejects a choice without them.

    Tools come from ``tools`` or ``mcp_servers``. The SDK merges ``extra_body`` over the named fields, so those
    authored there count too, and an authored ``extra_body.tool_choice`` is replaced.
    """
    extra_body = body.get("extra_body")
    effective = {**body, **extra_body} if isinstance(extra_body, dict) else body
    if tool_choice is None or not (effective.get("tools") or effective.get("mcp_servers")):
        return body
    choice = {"type": "none"}
    prepared = {**body, "tool_choice": choice}
    if isinstance(extra_body, dict) and "tool_choice" in extra_body:
        prepared["extra_body"] = {**extra_body, "tool_choice": choice}
    return prepared


def prepare_request_body(
    body: dict[str, Any],
    *,
    system: Sequence[str],
    route: ClaudeRouteKind,
    deferred_tool_names: frozenset[str],
    tool_choice: ToolChoice | None,
    extended_cache_time: bool,
    cache_system_prompt: bool,
    endpoint: str | None = None,
    automatic_breakpoint: bool = False,
) -> dict[str, Any]:
    """Return the request body as it goes on the wire.

    ``body`` is the request the adapter built around ``format_claude_messages``, and ``system`` holds that
    conversation's system texts. Repairs come first, then the deferred tool search, the tool choice, the system
    prompt, and finally the cache breakpoints when the model caches its prompt. The input body is never mutated.
    """
    prepared = without_unavailable_tool_references(body)
    prepared = with_leading_tool_results(prepared)
    # OpenRouter can serve the request on Bedrock, which has the smallest inline media budget.
    use_bedrock_budget = route == "bedrock_claude" or endpoint == ANTHROPIC_OPENROUTER_BASE_URL
    prepared = with_supported_inline_media(
        prepared,
        max_inline_bytes=BEDROCK_MAX_INLINE_MEDIA_BYTES if use_bedrock_budget else MAX_INLINE_MEDIA_BYTES,
        max_image_bytes=MAX_INLINE_IMAGE_BYTES
        if route == "anthropic" and not use_bedrock_budget
        else PARTNER_MAX_INLINE_IMAGE_BYTES,
    )
    prepared = _with_deferred_tool_search(prepared, deferred_tool_names)
    prepared = _with_tool_choice(prepared, tool_choice)
    cache_control = prompt_cache_control(extended_cache_time=extended_cache_time) if cache_system_prompt else None
    prepared = _with_system_prompt(prepared, system, cache_control)
    if cache_control is not None:
        prepared = _with_prompt_cache_ladder(
            prepared,
            cache_control,
            max_markers=MAX_CACHE_MARKERS - int(automatic_breakpoint),
        )
    return prepared
