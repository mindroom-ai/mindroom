"""Voice processing configuration models."""

from __future__ import annotations

from typing import Any, Literal, Self
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.ai_policy import AITags  # noqa: TC001 - Pydantic needs the runtime type
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import CredentialServiceName, OptionalNonBlankStr  # noqa: TC001
from mindroom.model_defaults import OPENAI_TRANSCRIPTION

__all__ = ["SpeechServiceConfig", "VoiceConfig", "VoiceSTTConfig", "normalize_speech_base_url"]

_RESERVED_SPEECH_OPTION_NAMES = frozenset({"api_key", "base_url", "client", "model"})


def _default_voice_stt_credentials_service(validated_data: dict[str, Any]) -> str | None:
    """Use the OpenAI credential service only for cloud STT."""
    return "openai" if validated_data["provider"] == "openai" else None


def normalize_speech_base_url(host: str | None) -> str | None:
    """Normalize a speech service root to an OpenAI-compatible ``/v1`` URL."""
    normalized = host.strip().rstrip("/") if host else ""
    if not normalized:
        return None
    return normalized if normalized.endswith("/v1") else f"{normalized}/v1"


class SpeechServiceConfig(BaseModel):
    """Configuration for one OpenAI-compatible speech service."""

    model_config = ConfigDict(extra="forbid")

    tags: AITags = Field(default_factory=list, description="AI policy tags for this speech backend")
    provider: Literal["openai", "openai_compatible"] = Field(
        default="openai",
        description="Speech provider adapter (OpenAI or an OpenAI-compatible endpoint)",
    )
    model: str = Field(description="Provider speech model name")
    api_key: OptionalNonBlankStr = Field(
        default=None,
        description="Optional service-specific API key",
        json_schema_extra=dashboard_hint(secret=True),
    )
    credentials_service: CredentialServiceName | None = Field(
        default=None,
        description="Optional named credential service containing the speech API key",
    )
    host: OptionalNonBlankStr = Field(default=None, description="Optional service root or /v1 base URL")
    extra_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific options passed to the speech adapter",
        json_schema_extra=dashboard_hint(secret=True),
    )

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str | None) -> str | None:
        """Require explicit HTTP endpoints and reject cloud-fallback-shaped blanks."""
        if value is None:
            return None
        normalized = value.rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            msg = "Speech host must be an HTTP(S) URL"
            raise ValueError(msg)
        return normalized

    @field_validator("extra_kwargs")
    @classmethod
    def validate_extra_kwargs(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Keep common connection fields on their typed configuration surface."""
        reserved = sorted(set(value).intersection(_RESERVED_SPEECH_OPTION_NAMES))
        if reserved:
            msg = "Speech extra_kwargs must not redefine: " + ", ".join(reserved)
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_connection(self) -> Self:
        """Require an explicit endpoint and credential source where applicable."""
        if self.provider == "openai_compatible" and self.host is None:
            msg = "OpenAI-compatible speech services require host"
            raise ValueError(msg)
        if self.provider == "openai" and self.api_key is None and self.credentials_service is None:
            msg = "OpenAI speech services require credentials_service or api_key"
            raise ValueError(msg)
        return self


class VoiceSTTConfig(SpeechServiceConfig):
    """Voice-message STT configuration with its historical model default."""

    model: str = Field(default=OPENAI_TRANSCRIPTION, description="STT model name")
    credentials_service: CredentialServiceName | None = Field(
        default_factory=_default_voice_stt_credentials_service,
        description="Named speech credential service, defaulting to OpenAI for cloud STT",
    )


class _VoiceLLMConfig(BaseModel):
    """Configuration for voice transcript normalization."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        default="default",
        description="Model for mention normalization and light ASR cleanup",
        json_schema_extra=dashboard_hint(reference="model"),
    )


class VoiceConfig(BaseModel):
    """Configuration for voice message handling."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable voice message processing")
    dictation: bool | None = Field(
        default=None,
        description="Enable streaming composer dictation via voice.stt (defaults to voice.enabled)",
    )
    visible_router_echo: bool = Field(
        default=True,
        title="Voice Transcript",
        description="Post the transcript of a voice message before the reply",
    )
    stt: VoiceSTTConfig = Field(
        default_factory=VoiceSTTConfig,
        description="STT configuration",
    )
    intelligence: _VoiceLLMConfig = Field(
        default_factory=_VoiceLLMConfig,
        description="Transcript normalization configuration",
    )

    @property
    def dictation_enabled(self) -> bool:
        """Return whether streaming composer dictation is enabled."""
        return self.dictation if self.dictation is not None else self.enabled
