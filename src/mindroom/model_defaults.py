"""Central default model identifiers for generated configs and built-in tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from mindroom.providers.model_families import parse_claude_model, parse_openai_gpt_version

__all__ = (
    "ANTHROPIC_BASE_URL_DEFAULT",
    "ANTHROPIC_OPENROUTER_BASE_URL",
    "ANTHROPIC_SYSTEM_UPDATE_MODELS",
    "AZURE_OPENAI_API_VERSION_DEFAULT",
    "CARTESIA_TTS",
    "CEREBRAS_HOST_DEFAULT",
    "CODEX_BASE_URL",
    "CODEX_GPT_ALIAS",
    "CODEX_GPT_ENDPOINT",
    "CONFIG_INIT_ADDITIONAL_MODELS",
    "CONFIG_INIT_HELPER_MODELS",
    "CONFIG_INIT_MODEL_ALTERNATIVES",
    "CONFIG_INIT_MODEL_PRESETS",
    "DEEPSEEK_BASE_URL_DEFAULT",
    "ELEVENLABS_TTS",
    "FAL_VIDEO",
    "GEMINI_DECISIONS_MODEL",
    "GOOGLE_IMAGE",
    "GOOGLE_VEO",
    "GROQ_HOST_DEFAULT",
    "GROQ_TRANSCRIPTION",
    "GROQ_TTS",
    "LLAMA_CPP_BASE_URL_DEFAULT",
    "LLAMA_CPP_GEMMA",
    "LLAMA_CPP_QWEN",
    "LOCAL_OPENAI_API_KEY_DEFAULT",
    "MEMORY_OLLAMA_LLM",
    "OLLAMA_GEMMA",
    "OLLAMA_HOST_DEFAULT",
    "OLLAMA_QWEN",
    "OPENAI_AVATAR_IMAGE",
    "OPENAI_AVATAR_PROMPT",
    "OPENAI_BASE_URL_DEFAULT",
    "OPENAI_DECISIONS_MODEL",
    "OPENAI_EMBEDDING_DIMENSIONS",
    "OPENAI_EMBEDDING_SMALL",
    "OPENAI_IMAGE",
    "OPENAI_LIVE_NATIVE_VIDEO",
    "OPENAI_TRANSCRIPTION",
    "OPENAI_TTS",
    "OPENROUTER_BASE_URL_DEFAULT",
    "OPENROUTER_SYSTEM_UPDATE_MODELS",
    "REPLICATE_VIDEO",
    "SENTENCE_TRANSFORMERS_DEFAULT",
    "TRUSTEDROUTER_APP_HEADERS",
    "TRUSTEDROUTER_BASE_URL_DEFAULT",
    "ZAI_BASE_URL_DEFAULT",
    "ModelPreset",
    "claude_rejects_sampling_controls",
    "llama_cpp_server_command",
    "openai_rejects_sampling_controls",
    "uses_official_codex_endpoint",
)


CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"


@dataclass(frozen=True)
class ModelPreset:
    """Provider/model pair used by generated configuration."""

    provider: str
    id: str
    context_window: int | None = None
    reasoning_effort: str | None = None
    display_name: str | None = None
    api: Literal["responses", "chat_completions"] | None = None

    def to_config_dict(self) -> dict[str, int | str | dict[str, str]]:
        """Return the minimal YAML-safe model config mapping."""
        config: dict[str, int | str | dict[str, str]] = {"provider": self.provider, "id": self.id}
        if self.display_name is not None:
            config["display_name"] = self.display_name
        if self.context_window is not None:
            config["context_window"] = self.context_window
        if self.api is not None:
            config["api"] = self.api
        if self.reasoning_effort is not None:
            config["extra_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        return config


_ANTHROPIC_FABLE = "claude-fable-5-2"
_ANTHROPIC_OPUS = "claude-opus-5-6"
_ANTHROPIC_SONNET = "claude-sonnet-5-6"
# Sonnet 5.6 can miscalculate when an update follows a calculation-only question.
ANTHROPIC_SYSTEM_UPDATE_MODELS = frozenset({"claude-opus-5-5", "claude-opus-5-6"})
_ANTHROPIC_HAIKU = "claude-haiku-5-5"
# The context window Claude Code gives a model id without its ``[1m]`` suffix.
_CLAUDE_CODE_CONTEXT_WINDOW = 200_000
# Bedrock serves Fable 5.2, Opus 5.6, and Sonnet 5.6 only on bedrock-runtime, not the bedrock-mantle
# endpoint `bedrock_claude` calls.
_AWS_BEDROCK_CLAUDE_FABLE = "anthropic.claude-fable-5-1"
_AWS_BEDROCK_CLAUDE_OPUS = "anthropic.claude-opus-5-5"
_AWS_BEDROCK_CLAUDE_SONNET = "anthropic.claude-sonnet-5-5"
_AWS_BEDROCK_CLAUDE_HAIKU = "anthropic.claude-haiku-5-5"
_CODEX_GPT = "gpt-6.2-sol"
CODEX_GPT_ALIAS = "gpt-5.6"
CODEX_GPT_ENDPOINT = "gpt-5.6-sol"
# Just under the Codex catalog's 95% effective budget (258,400) of its 272k context window.
_CODEX_CONTEXT_WINDOW = 258_000
_KIMI = "k3.1-pro"
_OPENAI_GPT = "gpt-6.3-astra"
_OPENAI_GPT_SOL = "gpt-6.2-sol"
_OPENAI_GPT_LUNA = "gpt-6-luna"
# The Decisions API serves only this model, so it does not follow the Luna default.
OPENAI_DECISIONS_MODEL = "gpt-6-luna"
GEMINI_DECISIONS_MODEL = "gemini-decision-2"
OPENAI_AVATAR_PROMPT = _OPENAI_GPT
_AZURE_OPENAI_DEFAULT_DEPLOYMENT = "your-azure-openai-deployment"

_GOOGLE_GEMINI_HELIUM = "gemini-helium"
GOOGLE_IMAGE = "gemini-nano-banana-3"
GOOGLE_VEO = "veo-3.1-generate-001"


def claude_rejects_sampling_controls(model_id: str) -> bool:
    """Return whether this Claude release rejects non-default sampling on OpenAI-compatible routes."""
    # Use the named model as a sampling fallback even if a preset can reroute the request.
    model_id = model_id.lower().split("@preset/", 1)[0]
    if (model := parse_claude_model(model_id)) is None:
        return False
    return model.is_mythos_preview or model.released_since((5, 0), opus=(4, 7), haiku=(5, 5))


def openai_rejects_sampling_controls(model_id: str) -> bool:
    """Return whether the GPT release mostly rejects non-default sampling values."""
    model_id = model_id.lower().split("@preset/", 1)[0]
    # Sampling also recognizes deployment IDs behind other gateways, e.g. azure/gpt-5_mini.
    version = parse_openai_gpt_version(model_id.rsplit("/", 1)[-1].replace("_", "-"))
    return version is not None and version >= (5, 0)


_OPENROUTER_CLAUDE_FABLE = "anthropic/claude-fable-5.2"
_OPENROUTER_CLAUDE_OPUS = "anthropic/claude-opus-5.6"
_OPENROUTER_CLAUDE_SONNET = "anthropic/claude-sonnet-5.6"
# OpenRouter models proven to take a system message inside the conversation, keep it in place, and follow it over the
# earlier system prompt (``providers/pipeline/prompt_hold.py``); a model joins once the same probes pass for it, so
# the ids are literal, unmoved by the preferred defaults.
OPENROUTER_SYSTEM_UPDATE_MODELS = frozenset({"anthropic/claude-opus-5.5", "anthropic/claude-opus-5.6"})
_OPENROUTER_CLAUDE_HAIKU = "anthropic/claude-haiku-5.5"
_OPENROUTER_GEMINI_HELIUM = f"google/{_GOOGLE_GEMINI_HELIUM}"
_OPENROUTER_OPENAI_GPT = f"openai/{_OPENAI_GPT}"
_OPENROUTER_OPENAI_SOL = f"openai/{_OPENAI_GPT_SOL}"
_OPENROUTER_OPENAI_LUNA = f"openai/{_OPENAI_GPT_LUNA}"
# Not the ":free" variant: guardrail/data-policy restricted keys (such as
# platform-provisioned hosted keys) have no endpoints for free models.
_OPENROUTER_NEMOTRON = "nvidia/nemotron-3.5-super-vl"
_OPENROUTER_DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
_OPENROUTER_GLM = "z-ai/glm-5.4"
_OPENROUTER_KIMI = "moonshotai/kimi-k3.1-pro"
_OPENROUTER_TENCENT_HY4 = "tencent/hy4"

# The public endpoints of the hosted providers; Groq's and Cerebras's are hosts their routes append an API path to.
OPENAI_BASE_URL_DEFAULT = "https://api.openai.com/v1"
# The newest generally available dated Azure OpenAI data-plane API version, which a model that sets no ``api_version``
# requests (https://github.com/Azure/azure-rest-api-specs, specification/cognitiveservices/data-plane/OpenAIInference/
# stable, checked 2026-10-27); Azure's later GA releases are the undated v1 API.
AZURE_OPENAI_API_VERSION_DEFAULT = "2024-10-21"
ANTHROPIC_BASE_URL_DEFAULT = "https://api.anthropic.com"
# Messages endpoint root; the Anthropic SDK appends /v1.
ANTHROPIC_OPENROUTER_BASE_URL = "https://openrouter.ai/api"
DEEPSEEK_BASE_URL_DEFAULT = "https://api.deepseek.com"
GROQ_HOST_DEFAULT = "https://api.groq.com"
CEREBRAS_HOST_DEFAULT = "https://api.cerebras.ai"
ZAI_BASE_URL_DEFAULT = "https://api.z.ai/api/paas/v4"
OPENROUTER_BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"
TRUSTEDROUTER_BASE_URL_DEFAULT = "https://api.trustedrouter.com/v1"
# Sent to TrustedRouter's own endpoint only; it names the app and carries no user data.
TRUSTEDROUTER_APP_HEADERS: Mapping[str, str] = MappingProxyType({"X-Title": "MindRoom"})

OLLAMA_GEMMA = "gemma4"
OLLAMA_QWEN = "qwen3.8:27b"
OLLAMA_HOST_DEFAULT = "http://localhost:11434"
# The context size config init's Ollama models ask Ollama to load, and so the size MindRoom fits history into.
_OLLAMA_CONTEXT_WINDOW = 32_768

LLAMA_CPP_GEMMA = "unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M"
LLAMA_CPP_QWEN = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"
LLAMA_CPP_BASE_URL_DEFAULT = "http://localhost:8080/v1"
LOCAL_OPENAI_API_KEY_DEFAULT = "sk-no-key-required"
_LOCAL_QWEN_PRESET_NAME = "qwen3_8_27b"
_LOCAL_QWEN_CONTEXT_WINDOW = 256_000
MEMORY_OLLAMA_LLM = OLLAMA_GEMMA

OPENAI_EMBEDDING_SMALL = "text-embedding-3-small"
_OPENAI_EMBEDDING_LARGE = "text-embedding-3-large"
_OPENROUTER_OPENAI_EMBEDDING_SMALL = f"openai/{OPENAI_EMBEDDING_SMALL}"
SENTENCE_TRANSFORMERS_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"

OPENAI_TRANSCRIPTION = "gpt-transcribe"
_OPENROUTER_OPENAI_TRANSCRIPTION = f"openai/{OPENAI_TRANSCRIPTION}"
OPENAI_TTS = "gpt-realtime-2.1-mini"
OPENAI_LIVE_NATIVE_VIDEO = "gpt-live-1.2"
OPENAI_IMAGE = "gpt-image-2.6-sunburst"
OPENAI_AVATAR_IMAGE = OPENAI_IMAGE

GROQ_TRANSCRIPTION = "whisper-large-v3"
GROQ_TTS = "canopylabs/orpheus-v1-english"

CARTESIA_TTS = "sonic-3.6"
ELEVENLABS_TTS = "eleven_v4"
FAL_VIDEO = "fal-ai/hunyuan-video-v1.5/text-to-video"
REPLICATE_VIDEO = "minimax/h3"

CONFIG_INIT_MODEL_PRESETS: Mapping[str, ModelPreset] = MappingProxyType(
    {
        "anthropic": ModelPreset("anthropic", _ANTHROPIC_SONNET, 1_000_000),
        "bedrock_claude": ModelPreset("bedrock_claude", _AWS_BEDROCK_CLAUDE_OPUS, 1_000_000),
        "azure": ModelPreset("azure", _AZURE_OPENAI_DEFAULT_DEPLOYMENT),
        "claude_code": ModelPreset(
            "claude_code",
            _ANTHROPIC_SONNET,
            _CLAUDE_CODE_CONTEXT_WINDOW,
            display_name="Claude Sonnet 5.6",
        ),
        "codex": ModelPreset("codex", _CODEX_GPT, _CODEX_CONTEXT_WINDOW, reasoning_effort="medium", display_name="Sol"),
        "github_copilot": ModelPreset("github_copilot", "auto", display_name="GitHub Copilot Auto"),
        "kimi": ModelPreset("kimi", _KIMI, 1_048_576),
        "llama_cpp": ModelPreset("llama_cpp", LLAMA_CPP_GEMMA, 128_000),
        "ollama": ModelPreset("ollama", OLLAMA_GEMMA, _OLLAMA_CONTEXT_WINDOW),
        "openai": ModelPreset("openai", _OPENAI_GPT, 1_050_000),
        "openrouter": ModelPreset("openrouter", _OPENROUTER_CLAUDE_SONNET, 1_000_000),
        # TrustedRouter lists these models under OpenRouter's ids.
        "trustedrouter": ModelPreset("trustedrouter", _OPENROUTER_CLAUDE_SONNET, 1_000_000),
        "vertexai_claude": ModelPreset("vertexai_claude", _ANTHROPIC_SONNET, 1_000_000),
    },
)

CONFIG_INIT_MODEL_ALTERNATIVES: Mapping[str, tuple[tuple[str, ModelPreset], ...]] = MappingProxyType(
    {
        "anthropic": (
            ("fable", ModelPreset("anthropic", _ANTHROPIC_FABLE, 1_000_000)),
            ("opus", ModelPreset("anthropic", _ANTHROPIC_OPUS, 1_000_000)),
            ("haiku", ModelPreset("anthropic", _ANTHROPIC_HAIKU, 1_000_000)),
        ),
        "bedrock_claude": (
            ("fable", ModelPreset("bedrock_claude", _AWS_BEDROCK_CLAUDE_FABLE, 1_000_000)),
            ("sonnet", ModelPreset("bedrock_claude", _AWS_BEDROCK_CLAUDE_SONNET, 1_000_000)),
            ("haiku", ModelPreset("bedrock_claude", _AWS_BEDROCK_CLAUDE_HAIKU, 1_000_000)),
        ),
        "openai": (
            ("openai_sol", ModelPreset("openai", _OPENAI_GPT_SOL, 1_050_000)),
            ("openai_luna", ModelPreset("openai", _OPENAI_GPT_LUNA, 1_050_000)),
        ),
        "openrouter": (
            ("astra", ModelPreset("openrouter", _OPENROUTER_OPENAI_GPT, 1_050_000)),
            ("sol", ModelPreset("openrouter", _OPENROUTER_OPENAI_SOL, 1_050_000)),
            ("luna", ModelPreset("openrouter", _OPENROUTER_OPENAI_LUNA, 1_050_000)),
            ("fable", ModelPreset("openrouter", _OPENROUTER_CLAUDE_FABLE, 1_000_000)),
            ("opus", ModelPreset("openrouter", _OPENROUTER_CLAUDE_OPUS, 1_000_000)),
            ("haiku", ModelPreset("openrouter", _OPENROUTER_CLAUDE_HAIKU, 1_000_000)),
            ("gemini_helium", ModelPreset("openrouter", _OPENROUTER_GEMINI_HELIUM, 1_048_576)),
            ("deepseek", ModelPreset("openrouter", _OPENROUTER_DEEPSEEK, 1_048_576)),
            ("glm", ModelPreset("openrouter", _OPENROUTER_GLM, 1_048_576)),
            ("kimi", ModelPreset("openrouter", _OPENROUTER_KIMI, 1_048_576)),
            ("tencent_hy4", ModelPreset("openrouter", _OPENROUTER_TENCENT_HY4, 1_048_576)),
            ("nemotron", ModelPreset("openrouter", _OPENROUTER_NEMOTRON, 1_048_576)),
        ),
        "trustedrouter": (
            ("astra", ModelPreset("trustedrouter", _OPENROUTER_OPENAI_GPT, 1_050_000)),
            ("sol", ModelPreset("trustedrouter", _OPENROUTER_OPENAI_SOL, 1_050_000)),
            ("luna", ModelPreset("trustedrouter", _OPENROUTER_OPENAI_LUNA, 1_050_000)),
            ("fable", ModelPreset("trustedrouter", _OPENROUTER_CLAUDE_FABLE, 1_000_000)),
            ("opus", ModelPreset("trustedrouter", _OPENROUTER_CLAUDE_OPUS, 1_000_000)),
            ("haiku", ModelPreset("trustedrouter", _OPENROUTER_CLAUDE_HAIKU, 1_000_000)),
            ("gemini_helium", ModelPreset("trustedrouter", _OPENROUTER_GEMINI_HELIUM, 1_048_576)),
            ("deepseek", ModelPreset("trustedrouter", _OPENROUTER_DEEPSEEK, 1_048_576)),
            ("glm", ModelPreset("trustedrouter", _OPENROUTER_GLM, 1_048_576)),
            ("kimi", ModelPreset("trustedrouter", _OPENROUTER_KIMI, 1_048_576)),
            ("tencent_hy4", ModelPreset("trustedrouter", _OPENROUTER_TENCENT_HY4, 1_048_576)),
            ("nemotron", ModelPreset("trustedrouter", _OPENROUTER_NEMOTRON, 1_048_576)),
        ),
        "vertexai_claude": (
            ("fable", ModelPreset("vertexai_claude", _ANTHROPIC_FABLE, 1_000_000)),
            ("opus", ModelPreset("vertexai_claude", _ANTHROPIC_OPUS, 1_000_000)),
            ("haiku", ModelPreset("vertexai_claude", _ANTHROPIC_HAIKU, 1_000_000)),
        ),
    },
)

# Extra named models that config init writes next to `models.default`.
CONFIG_INIT_ADDITIONAL_MODELS: Mapping[str, tuple[tuple[str, ModelPreset], ...]] = MappingProxyType(
    {
        "claude_code": (
            (
                "opus",
                ModelPreset(
                    "claude_code",
                    _ANTHROPIC_OPUS,
                    _CLAUDE_CODE_CONTEXT_WINDOW,
                    display_name="Claude Opus 5.6",
                ),
            ),
            (
                "haiku",
                ModelPreset(
                    "claude_code",
                    _ANTHROPIC_HAIKU,
                    _CLAUDE_CODE_CONTEXT_WINDOW,
                    display_name="Claude Haiku 5.5",
                ),
            ),
        ),
        "codex": (
            (
                "astra",
                ModelPreset(
                    "codex",
                    _OPENAI_GPT,
                    _CODEX_CONTEXT_WINDOW,
                    reasoning_effort="medium",
                    display_name="Astra",
                ),
            ),
            (
                "luna",
                ModelPreset(
                    "codex",
                    _OPENAI_GPT_LUNA,
                    _CODEX_CONTEXT_WINDOW,
                    reasoning_effort="low",
                    display_name="Luna",
                ),
            ),
        ),
        "llama_cpp": ((_LOCAL_QWEN_PRESET_NAME, ModelPreset("llama_cpp", LLAMA_CPP_QWEN, _LOCAL_QWEN_CONTEXT_WINDOW)),),
        "ollama": ((_LOCAL_QWEN_PRESET_NAME, ModelPreset("ollama", OLLAMA_QWEN, _OLLAMA_CONTEXT_WINDOW)),),
    },
)

# Additional model that config init assigns to the router and thread summaries (with their one-shot tags).
CONFIG_INIT_HELPER_MODELS: Mapping[str, str] = MappingProxyType({"claude_code": "haiku", "codex": "luna"})

_SAAS_MODEL_PRESETS: Mapping[str, ModelPreset] = MappingProxyType(
    {
        "default": ModelPreset(
            "openrouter",
            _OPENROUTER_OPENAI_SOL,
            1_050_000,
            api="responses",
            reasoning_effort="low",
        ),
        "astra": ModelPreset("openrouter", _OPENROUTER_OPENAI_GPT, 1_050_000),
        "sol": ModelPreset("openrouter", _OPENROUTER_OPENAI_SOL, 1_050_000),
        "luna": ModelPreset("openrouter", _OPENROUTER_OPENAI_LUNA, 1_050_000),
        "fable": ModelPreset("openrouter", _OPENROUTER_CLAUDE_FABLE, 1_000_000),
        "opus": ModelPreset("openrouter", _OPENROUTER_CLAUDE_OPUS, 1_000_000),
        "sonnet": ModelPreset("openrouter", _OPENROUTER_CLAUDE_SONNET, 1_000_000),
        "haiku": ModelPreset("openrouter", _OPENROUTER_CLAUDE_HAIKU, 1_000_000),
        "gemini_helium": ModelPreset("openrouter", _OPENROUTER_GEMINI_HELIUM, 1_048_576),
        "deepseek": ModelPreset("openrouter", _OPENROUTER_DEEPSEEK, 1_048_576),
        "glm": ModelPreset("openrouter", _OPENROUTER_GLM, 1_048_576),
        "kimi": ModelPreset("openrouter", _OPENROUTER_KIMI, 1_048_576),
        "tencent_hy4": ModelPreset("openrouter", _OPENROUTER_TENCENT_HY4, 1_048_576),
        "nemotron": ModelPreset("openrouter", _OPENROUTER_NEMOTRON, 1_048_576),
    },
)

OPENAI_EMBEDDING_DIMENSIONS: Mapping[str, int] = MappingProxyType(
    {
        _OPENAI_EMBEDDING_LARGE: 3072,
        OPENAI_EMBEDDING_SMALL: 1536,
    },
)


def llama_cpp_server_command(model_id: str) -> str:
    """Return the llama.cpp OpenAI-compatible server command for a Hugging Face GGUF ref."""
    return f"llama-server -hf {model_id} --host 127.0.0.1 --port 8080"


def uses_official_codex_endpoint(extra: Mapping[str, object]) -> bool:
    """Check the effective endpoint before letting MindRoom-managed OAuth credentials reach it."""
    params = extra.get("client_params")
    endpoint = (params.get("base_url") if isinstance(params, Mapping) else None) or extra.get("base_url")
    return not endpoint or (isinstance(endpoint, str) and endpoint.rstrip("/") == CODEX_BASE_URL)
