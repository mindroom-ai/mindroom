"""MindRoom Chat UI action tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mindroom.custom_tools.ui_destinations import validate_ui_destination
from mindroom.tool_system.declarations import (
    ApprovalAlias,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.custom_tools.chat_ui import ChatUITools
    from mindroom.custom_tools.ui_destinations import ValidatedDestination

__all__ = ["chat_ui_tools"]


def _resolve_call(destination: object, params: object) -> ValidatedDestination | None:
    if not isinstance(destination, str) or (params is not None and not isinstance(params, dict)):
        return None
    try:
        # The destination validator checks key and value types in the untrusted argument map.
        return validate_ui_destination(destination, cast("dict[str, str] | None", params))
    except ValueError:
        return None


def _settings_projections(
    resolved: ValidatedDestination,
    *,
    excluding: str | None = None,
) -> list[Mapping[str, object]]:
    if resolved.legacy_tool != "open_settings":
        return []
    if resolved.destination == "settings":
        # The settings root opens at the legacy default when it does not focus a tile.
        resolved = validate_ui_destination("settings/general")
    setting = {"setting": resolved.params["setting"]} if "setting" in resolved.params else {}
    return [
        {"section": section, **setting}
        for destination in (resolved.destination, *resolved.aliases)
        if (section := destination.removeprefix("settings/")) != excluding
    ]


def _judge_open_ui_as_settings(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    resolved = _resolve_call(arguments.get("destination"), arguments.get("params"))
    return None if resolved is None else _settings_projections(resolved)


def _judge_open_ui_as_panel(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    resolved = _resolve_call(arguments.get("destination"), arguments.get("params"))
    if resolved is None:
        return None
    if resolved.legacy_tool != "open_panel":
        return []
    return [{"panel": resolved.destination.removeprefix("room/panel/")}]


def _judge_settings_aliases(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    # A new canonical spelling must not bypass a rule naming the same legacy settings section.
    section = arguments.get("section", "general")
    if not isinstance(section, str):
        return None
    setting = arguments.get("setting")
    resolved = _resolve_call(f"settings/{section}", {"setting": setting} if setting is not None else None)
    if resolved is None:
        return None
    # An omitted section does not participate in the initial argument-rule match.
    return _settings_projections(resolved, excluding=section if "section" in arguments else None)


@register_tool_with_metadata(
    name="chat_ui",
    file_access=ToolFileAccess.AGENT,
    display_name="Chat UI",
    description="Find and open MindRoom Chat destinations or show interactive canvases (when enabled)",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    config_fields=[
        bool_config_field(
            "enable_show_canvas",
            "Enable Show Canvas",
            default=False,
            description="Let the agent show interactive web pages in the Canvas panel. "
            "MindRoom Chat shows them unless its deployment turns canvases off (mindroom.canvas.enabled).",
        ),
        bool_config_field(
            "enable_canvas_libraries",
            "Enable Canvas Libraries",
            default=False,
            description="Tell the agent its canvas pages may load libraries from https://cdn.jsdelivr.net/npm/. "
            "Needs enable_show_canvas, and MindRoom Chat must also allow them (mindroom.canvas.libraries).",
        ),
        bool_config_field(
            "enable_canvas_remote_assets",
            "Enable Canvas Remote Assets",
            default=False,
            description="Tell the agent its canvas pages may load images, styles, fonts, media and scripts from any https: address. "
            "Needs enable_show_canvas, and MindRoom Chat must also allow them (mindroom.canvas.remoteAssets).",
        ),
    ],
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="PanelsTopLeft",
    icon_color="text-violet-500",
    docs_url="https://docs.mindroom.chat/tools/chat-ui/",
    function_names=("find_ui", "open_ui", "open_settings", "open_panel", "show_canvas", "read_canvas_state"),
    approval_aliases={
        "open_ui": (
            ApprovalAlias(judged_as="open_settings", judge=_judge_open_ui_as_settings),
            ApprovalAlias(judged_as="open_panel", judge=_judge_open_ui_as_panel),
        ),
        "open_settings": ApprovalAlias(judged_as="open_settings", judge=_judge_settings_aliases),
    },
    managed_init_args=(ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT, ToolManagedInitArg.FILE_ACCESS),
)
def chat_ui_tools() -> type[ChatUITools]:
    """Return bounded MindRoom Chat UI action tools."""
    from mindroom.custom_tools.chat_ui import ChatUITools

    return ChatUITools
