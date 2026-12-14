"""Cartesia tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.model_defaults import CARTESIA_TTS
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.cartesia import CartesiaTools

__all__ = ["cartesia_tools"]


@register_tool_with_metadata(
    name="cartesia",
    file_access=ToolFileAccess.NONE,
    display_name="Cartesia",
    description="Voice AI services including text-to-speech and voice localization",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="VolumeX",
    icon_color="text-purple-500",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("CARTESIA_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="model_id",
            label="Model ID",
            type="text",
            required=False,
            default=CARTESIA_TTS,
        ),
        ConfigField(
            name="default_voice_id",
            label="Default Voice ID",
            type="text",
            required=False,
            default="78ab82d5-25be-4f7d-82b3-7ad64e5b85b2",
        ),
        bool_config_field("enable_text_to_speech", "Enable Text To Speech"),
        bool_config_field("enable_list_voices", "Enable List Voices"),
        bool_config_field("enable_localize_voice", "Enable Localize Voice", default=False),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["cartesia"],
    docs_url="https://docs.mindroom.chat/tools/ai-and-generation/#cartesia",
    function_names=("cartesia_list_voices", "cartesia_localize_voice", "cartesia_text_to_speech"),
)
def cartesia_tools() -> type[CartesiaTools]:
    """Return Cartesia tools for voice AI services."""
    from mindroom.custom_tools.cartesia import CartesiaTools

    return CartesiaTools
