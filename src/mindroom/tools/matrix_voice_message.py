"""Native Matrix voice-message tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.model_defaults import OPENAI_TTS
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
    from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools


@register_tool_with_metadata(
    name="matrix_voice_message",
    file_access=ToolFileAccess.NONE,
    display_name="Matrix Voice Message",
    description="Turn text into speech and send it as a Matrix voice message",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    requires_room_context=True,
    icon="Mic",
    icon_color="text-green-500",
    config_fields=[
        ConfigField(
            name="api_key",
            label="TTS API Key",
            type="password",
            required=False,
            default=None,
            description="When empty, OpenAI models use OPENAI_API_KEY and OpenRouter voice models use OPENROUTER_API_KEY.",
        ),
        ConfigField(
            name="model",
            label="TTS Model",
            type="text",
            required=False,
            default=OPENAI_TTS,
            description="gpt-realtime IDs use the OpenAI Realtime API, other plain IDs use OpenAI, and provider-prefixed IDs (e.g. hexgrad/kokoro-82m) route through OpenRouter.",
        ),
        ConfigField(
            name="base_url",
            label="OpenAI-Compatible TTS Base URL",
            type="url",
            required=False,
            default=None,
            description="OpenAI-compatible speech endpoint (e.g. a local Kokoro server, with the model set to one it serves); leave empty to use OpenAI or OpenRouter based on the model ID.",
        ),
        ConfigField(
            name="voice",
            label="Voice",
            type="text",
            required=False,
            default="alloy",
        ),
        ConfigField(
            name="response_format",
            label="Audio Response Format",
            type="text",
            required=False,
            default="opus",
            description="Audio format the TTS endpoint returns: aac, flac, mp3, opus, or wav. Non-opus formats require ffmpeg and ffprobe. OpenRouter voice models always use mp3, and gpt-realtime models ignore this and require ffmpeg and ffprobe.",
        ),
    ],
    agent_override_fields=[
        bool_config_field(
            "allow_in_locked_rooms",
            "Allow in Locked Rooms",
            default=False,
            description="Requires base_url in the agent tool configuration or an operator-configured TTS_URL. OpenRouter requires base_url.",
        ),
    ],
    dependencies=["openai"],
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_voice_message",
    function_names=("matrix_voice_message",),
)
def matrix_voice_message_tools() -> type[MatrixVoiceMessageTools]:
    """Return native Matrix voice-message tools."""
    from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools

    return MatrixVoiceMessageTools
