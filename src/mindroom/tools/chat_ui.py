"""MindRoom Chat UI action tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.custom_tools.ui_destinations import settings_destination_call, validate_ui_destination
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
    try:
        return validate_ui_destination(destination, params)
    except ValueError:
        return None


def _settings_sections(resolved: ValidatedDestination, *, supplied: str | None = None) -> tuple[str, ...]:
    if resolved.legacy_tool != "open_settings":
        return ()
    # Focused tiles do not emit a legacy action, but their owning page can name its legacy section.
    wire = validate_ui_destination(resolved.destination).wire if "setting" in resolved.params else resolved.wire
    sections = tuple(path.removeprefix("settings/") for path in (resolved.destination, *resolved.aliases))
    preferred = wire.legacy_value if wire is not None else supplied
    return sections if preferred is None else (preferred, *(section for section in sections if section != preferred))


def _settings_arguments(
    arguments: Mapping[str, object],
    resolved: ValidatedDestination,
    section: str | None,
) -> dict[str, object]:
    """Project only Settings fields, keeping effective framework arguments and legacy omissions."""
    projected = {name: value for name, value in arguments.items() if name not in {"section", "setting"}}
    if section is not None:
        projected["section"] = section
    if (setting := resolved.params.get("setting")) is not None:
        projected["setting"] = setting
    return projected


def _legacy_arguments(arguments: Mapping[str, object]) -> dict[str, object]:
    """Leave effective framework arguments intact when replacing open_ui's catalog fields."""
    return {name: value for name, value in arguments.items() if name not in {"destination", "params"}}


def _judge_open_ui_as_settings(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    resolved = _resolve_call(arguments.get("destination"), arguments.get("params"))
    if resolved is None:
        return None
    legacy = _legacy_arguments(arguments)
    return [_settings_arguments(legacy, resolved, section) for section in _settings_sections(resolved)]


def _judge_open_ui_as_panel(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    resolved = _resolve_call(arguments.get("destination"), arguments.get("params"))
    if resolved is None:
        return None
    if resolved.legacy_tool != "open_panel":
        return []
    return [{**_legacy_arguments(arguments), "panel": resolved.destination.removeprefix("room/panel/")}]


def _judge_settings_aliases(arguments: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    # A new canonical spelling must not bypass a rule naming the same legacy settings section.
    section = arguments.get("section", "general")
    if not isinstance(section, str):
        return None
    resolved = _resolve_call(*settings_destination_call(section, arguments.get("setting")))
    if resolved is None:
        return None
    sections = _settings_sections(resolved, supplied=section)
    # Keep the legacy omission; new spellings use the established wire section.
    spellings: list[Mapping[str, object]] = [
        _settings_arguments(arguments, resolved, equivalent) for equivalent in sections
    ]
    if "section" not in arguments:
        spellings.insert(0, _settings_arguments(arguments, resolved, None))
    return spellings


def _judge_panel_default(arguments: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [] if "panel" in arguments else [arguments, {**arguments, "panel": "members"}]


@register_tool_with_metadata(
    name="chat_ui",
    file_access=ToolFileAccess.AGENT,
    display_name="Chat UI",
    description=(
        "Find or open MindRoom Chat destinations (Computer/Members panels, Settings, Connections); "
        "show interactive canvases when enabled"
    ),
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
            ApprovalAlias(judged_as="open_settings", judge=_judge_open_ui_as_settings, equivalent_spellings=True),
            ApprovalAlias(judged_as="open_panel", judge=_judge_open_ui_as_panel),
        ),
        "open_settings": ApprovalAlias(
            judged_as="open_settings",
            judge=_judge_settings_aliases,
            equivalent_spellings=True,
        ),
        "open_panel": ApprovalAlias(judged_as="open_panel", judge=_judge_panel_default, equivalent_spellings=True),
    },
    managed_init_args=(ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT, ToolManagedInitArg.FILE_ACCESS),
)
def chat_ui_tools() -> type[ChatUITools]:
    """Return bounded MindRoom Chat UI action tools."""
    from mindroom.custom_tools.chat_ui import ChatUITools

    return ChatUITools
