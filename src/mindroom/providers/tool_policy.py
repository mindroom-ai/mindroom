"""Wire policy for ``tool_choice="none"``: never select a tool, even if the request keeps tool schemas.

Participation decisions and judgments expect JSON; a draft reply does not. An adapter may also need to turn off
provider-managed tools where its provider does not reliably honour a disabled selection.

Adapters that keep live sessions also ask here whether a request is one-off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

    from mindroom.llm.provider import ModelRequest, ToolChoice

__all__ = ["disable_tool_selection", "disables_tools", "is_one_off"]


def disables_tools(tool_choice: ToolChoice | None) -> bool:
    """Return whether a request with ``tool_choice`` must prevent tool selection and provider-managed execution."""
    return tool_choice == "none"


def is_one_off(request: ModelRequest) -> bool:
    """Return whether ``request`` forbids tools or turns the prompt cache off, as decisions and summaries do.

    When its adapter has to start a new session, it does not supersede the conversation's resting sessions and does
    not keep the new one idle. A full registry can still evict a resting session to make room.
    """
    return disables_tools(request.tool_choice) or request.overrides.prompt_cache is False


def disable_tool_selection(
    request_params: dict[str, Any],
    tool_choice: ToolChoice | None,
    *,
    disabled_choice: str | dict[str, str] = "none",
    tool_fields: tuple[str, ...] = ("tools",),
) -> dict[str, Any]:
    """Disable tool selection, omitting the choice entirely if no tools are offered.

    The SDK merges ``extra_body`` over the named fields, so it can both supply tools and override the choice.
    """
    if not disables_tools(tool_choice):
        return request_params
    extra_body = request_params.get("extra_body")
    effective = {**request_params, **extra_body} if isinstance(extra_body, dict) else request_params
    choice = disabled_choice if any(effective.get(field) for field in tool_fields) else None
    prepared = dict(request_params)
    if isinstance(extra_body, dict) and "tool_choice" in extra_body:
        extra_body = dict(extra_body)
        extra_body.pop("tool_choice")
        if choice is not None:
            extra_body["tool_choice"] = choice
        prepared["extra_body"] = extra_body
    if choice is None:
        prepared.pop("tool_choice", None)
    else:
        prepared["tool_choice"] = choice
    return prepared
