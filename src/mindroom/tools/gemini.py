"""Gemini tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.model_defaults import GOOGLE_IMAGE, GOOGLE_VEO
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.gemini_media import GeminiTools

__all__ = ["gemini_tools"]


@register_tool_with_metadata(
    name="gemini",
    file_access=ToolFileAccess.NONE,
    display_name="Gemini",
    description="Google AI API services for generating images and videos using Gemini models",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="SiGooglegemini",
    icon_color="text-blue-500",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("GOOGLE_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        bool_config_field("vertexai", "Vertexai", default=False),
        ConfigField(
            name="project_id",
            env=("GOOGLE_CLOUD_PROJECT",),
            label="Project ID",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="location",
            env=("GOOGLE_CLOUD_LOCATION",),
            label="Location",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="image_generation_model",
            label="Image Generation Model",
            type="text",
            required=False,
            default=GOOGLE_IMAGE,
        ),
        ConfigField(
            name="video_generation_model",
            label="Video Generation Model",
            type="text",
            required=False,
            default=GOOGLE_VEO,
        ),
        bool_config_field("enable_generate_image", "Enable Generate Image"),
        bool_config_field("enable_generate_video", "Enable Generate Video"),
        bool_config_field("all", "All", default=False),
    ],
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS,),
    dependencies=["google-genai"],
    docs_url="https://docs.mindroom.chat/tools/ai-and-generation/#gemini",
    function_names=("gemini_generate_image", "gemini_generate_video"),
)
def gemini_tools() -> type[GeminiTools]:
    """Return Gemini tools for image and video generation."""
    from mindroom.custom_tools.gemini_media import GeminiTools

    return GeminiTools
