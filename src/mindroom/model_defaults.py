"""Central default model identifiers for generated configs and built-in tools."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = (
    "ANTHROPIC_BASE_URL_DEFAULT",
    "ANTHROPIC_OPENROUTER_BASE_URL",
    "AZURE_OPENAI_API_VERSION_DEFAULT",
    "CARTESIA_TTS",
    "CEREBRAS_HOST_DEFAULT",
    "CLAUDE_BEDROCK_UNCHECKED_THINKING_MODELS",
    "CLAUDE_NATIVE_COMPACTION_MODEL_PREFIXES",
    "CLAUDE_NO_FORCED_TOOL_MODEL_PREFIXES",
    "CLAUDE_PREFIX_CHECKED_THINKING_MODELS",
    "CLAUDE_PROVIDER_DEFAULT_SAMPLING_MODELS",
    "CODEX_GPT_ALIAS",
    "CODEX_GPT_ENDPOINT",
    "CONFIG_INIT_ADDITIONAL_MODELS",
    "CONFIG_INIT_HELPER_MODELS",
    "CONFIG_INIT_MODEL_ALTERNATIVES",
    "CONFIG_INIT_MODEL_PRESETS",
    "DEEPSEEK_BASE_URL_DEFAULT",
    "ELEVENLABS_TTS",
    "FAL_VIDEO",
    "GOOGLE_IMAGE",
    "GOOGLE_PROVIDER_DEFAULT_SAMPLING_MODEL_SUFFIXES",
    "GOOGLE_VEO",
    "GROQ_HOST_DEFAULT",
    "GROQ_TRANSCRIPTION",
    "GROQ_TTS",
    "LLAMA_CPP_BASE_URL_DEFAULT",
    "LLAMA_CPP_GEMMA",
    "LLAMA_CPP_QWEN",
    "LOCAL_OPENAI_API_KEY_DEFAULT",
    "LOCAL_QWEN_CONTEXT_WINDOW",
    "LOCAL_QWEN_PRESET_NAME",
    "MEMORY_OLLAMA_LLM",
    "OLLAMA_GEMMA",
    "OLLAMA_HOST_DEFAULT",
    "OLLAMA_QWEN",
    "OPENAI_AVATAR_IMAGE",
    "OPENAI_AVATAR_PROMPT",
    "OPENAI_BASE_URL_DEFAULT",
    "OPENAI_DECISIONS_MODEL",
    "OPENAI_EMBEDDING_DIMENSIONS",
    "OPENAI_EMBEDDING_LARGE",
    "OPENAI_EMBEDDING_SMALL",
    "OPENAI_GPT_LUNA",
    "OPENAI_GPT_SOL",
    "OPENAI_IMAGE",
    "OPENAI_IMAGE_ORIGINAL_NO_PATCH_BUDGET_PREFIXES",
    "OPENAI_IMAGE_PATCH_MODEL_PREFIXES",
    "OPENAI_TOOL_SEARCH_MIN_GPT_VERSION",
    "OPENAI_TRANSCRIPTION",
    "OPENAI_TTS",
    "OPENROUTER_BASE_URL_DEFAULT",
    "OPENROUTER_OPENAI_EMBEDDING_SMALL",
    "OPENROUTER_OPENAI_LUNA",
    "OPENROUTER_OPENAI_TRANSCRIPTION",
    "OPENROUTER_SYSTEM_UPDATE_MODELS",
    "REPLICATE_VIDEO",
    "SAAS_MODEL_PRESETS",
    "SENTENCE_TRANSFORMERS_DEFAULT",
    "TOOL_SEARCH_UNSUPPORTED_MODEL_ID_PREFIXES",
    "ZAI_BASE_URL_DEFAULT",
    "ModelPreset",
    "claude_rejects_sampling_controls",
    "llama_cpp_server_command",
    "openai_rejects_sampling_controls",
)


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
_ANTHROPIC_OPUS = "claude-opus-5-5"
_ANTHROPIC_SONNET = "claude-sonnet-5-5"
_ANTHROPIC_HAIKU = "claude-haiku-5-5"
# The context window Claude Code gives a model id without its ``[1m]`` suffix.
_CLAUDE_CODE_CONTEXT_WINDOW = 200_000
# Prefixes also cover newer point releases (claude-sonnet-5 matches claude-sonnet-5-5).
CLAUDE_NATIVE_COMPACTION_MODEL_PREFIXES = (
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-haiku-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-mythos-preview",
)
# Claude models that reject forced tool use on every request
# (https://platform.claude.com/docs/en/build-with-claude/thinking#limits-and-feature-compatibility).
# Literal ids, because a model keeps the rule after the preferred defaults move on from it.
CLAUDE_NO_FORCED_TOOL_MODEL_PREFIXES = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
# Claude models that predate tool_search_tool_regex_20251119 (Opus 4.1 and
# earlier — a closed set, so new releases take the native tool-search path
# without a list update). Prefixes cover the aliases plus the dated
# `-YYYYMMDD` and Vertex `@YYYYMMDD` snapshot spellings.
TOOL_SEARCH_UNSUPPORTED_MODEL_ID_PREFIXES = (
    "claude-2",
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-20250514",
    "claude-opus-4@",
    "claude-sonnet-4-0",
    "claude-sonnet-4-20250514",
    "claude-sonnet-4@",
)
# Claude in Amazon Bedrock (the bedrock-mantle endpoint `bedrock_claude` calls) does not serve Fable 5.2, which
# Bedrock offers on its bedrock-runtime endpoint only, so this route keeps Fable 5.1.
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
_OPENAI_GPT = "gpt-6.2-astra"
OPENAI_GPT_SOL = "gpt-6.2-sol"
OPENAI_GPT_LUNA = "gpt-6-luna"
# The Decisions API serves only this model, so it does not follow the Luna default.
OPENAI_DECISIONS_MODEL = "gpt-6-luna"
# OpenAI model families whose models mostly reject sampling values other than their defaults, as gpt-5-mini, gpt-5.5,
# and gpt-6-luna reject temperature 0.1; ``openai_rejects_sampling_controls`` matches their ids, and each caller
# decides which parameters it drops.
_OPENAI_PROVIDER_DEFAULT_SAMPLING_MODEL_PREFIXES = ("gpt-5", "gpt-6")
# Original detail preserves patch coverage on these models; the provider's
# separate rejection limit and maximum pixel dimension still apply.
OPENAI_IMAGE_ORIGINAL_NO_PATCH_BUDGET_PREFIXES = ("gpt-6", "gpt-5.6")
OPENAI_IMAGE_PATCH_MODEL_PREFIXES = (*OPENAI_IMAGE_ORIGINAL_NO_PATCH_BUDGET_PREFIXES, "gpt-5.5", "gpt-5.4")
# OpenAI's Responses-API tool_search tool requires gpt-5.4 or newer; gating
# parses the gpt-N.M version from the model id so new releases take the
# native tool-search path without a list update.
OPENAI_TOOL_SEARCH_MIN_GPT_VERSION = (5, 4)
OPENAI_AVATAR_PROMPT = _OPENAI_GPT
_AZURE_OPENAI_DEFAULT_DEPLOYMENT = "your-azure-openai-deployment"

_GOOGLE_GEMINI_HYDROGEN = "gemini-4-hydrogen"
GOOGLE_IMAGE = "gemini-nano-banana-2.1"
GOOGLE_VEO = "veo-3.1-generate-001"
# Direct Gemini API models whose requests keep the provider's sampling defaults. Literal ids, like the Claude lists
# below, because a model keeps its sampling rule after the preferred defaults move on from it.
GOOGLE_PROVIDER_DEFAULT_SAMPLING_MODEL_SUFFIXES = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
# The Claude models that reject non-default temperature, top_p, and top_k on every request, Claude 4.7 and later plus
# Mythos Preview (https://platform.claude.com/docs/en/build-with-claude/thinking#sampling-parameters), by the start of
# their hyphenated and dotted ids; newer generations join them. Literal ids, because a model keeps the rule after the
# preferred defaults move on from it.
CLAUDE_PROVIDER_DEFAULT_SAMPLING_MODELS = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-mythos-preview",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4.8",
    "claude-opus-4-7",
    "claude-opus-4.7",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-haiku-5.5",
)

# The Claude models whose API checks each replayed thinking block against the system prompt, tools, and messages sent
# before it (https://platform.claude.com/docs/en/build-with-claude/preserved-thinking); newer generations join them.
# Literal ids, because a model keeps the check after the preferred defaults move on from it.
CLAUDE_PREFIX_CHECKED_THINKING_MODELS = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
)
# The checked models whose replayed thinking Bedrock does not check
# (https://platform.claude.com/docs/en/build-with-claude/preserved-thinking#feature-availability), so their earlier
# turns keep their thinking there.
CLAUDE_BEDROCK_UNCHECKED_THINKING_MODELS = ("claude-mythos-5-1",)


def claude_rejects_sampling_controls(model_id: str) -> bool:
    """Return whether a Claude model id rejects non-default ``temperature``, ``top_p``, and ``top_k``.

    Every spelling of a listed model's id contains its name: direct, dated, Vertex ``@`` snapshot, Bedrock region and
    version, and gateway path or prefix.
    """
    folded = model_id.casefold()
    return any(name in folded for name in CLAUDE_PROVIDER_DEFAULT_SAMPLING_MODELS)


def openai_rejects_sampling_controls(model_id: str) -> bool:
    """Return whether an OpenAI model id names a GPT-5 or GPT-6 model, which mostly reject non-default sampling values.

    The id may carry a gateway prefix such as OpenRouter's ``openai/``, in any letter case.
    """
    return model_id.casefold().rsplit("/", 1)[-1].startswith(_OPENAI_PROVIDER_DEFAULT_SAMPLING_MODEL_PREFIXES)


_OPENROUTER_CLAUDE_FABLE = "anthropic/claude-fable-5.2"
_OPENROUTER_CLAUDE_OPUS = "anthropic/claude-opus-5.5"
_OPENROUTER_CLAUDE_SONNET = "anthropic/claude-sonnet-5.5"
# OpenRouter models proven to take a system message inside the conversation, keep it in place, and follow it over the
# earlier system prompt (``providers/pipeline/prompt_hold.py``); a model joins once the same probes pass for it, so
# the ids are literal, unmoved by the preferred defaults.
OPENROUTER_SYSTEM_UPDATE_MODELS = frozenset({"anthropic/claude-opus-5.5"})
_OPENROUTER_CLAUDE_HAIKU = "anthropic/claude-haiku-5.5"
_OPENROUTER_GEMINI_HYDROGEN = f"google/{_GOOGLE_GEMINI_HYDROGEN}"
_OPENROUTER_OPENAI_GPT = f"openai/{_OPENAI_GPT}"
_OPENROUTER_OPENAI_SOL = f"openai/{OPENAI_GPT_SOL}"
OPENROUTER_OPENAI_LUNA = f"openai/{OPENAI_GPT_LUNA}"
# Not the ":free" variant: guardrail/data-policy restricted keys (such as
# platform-provisioned hosted keys) have no endpoints for free models.
_OPENROUTER_NEMOTRON = "nvidia/nemotron-3.5-super-vl"
_OPENROUTER_DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
_OPENROUTER_GLM = "z-ai/glm-5.3"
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

OLLAMA_GEMMA = "gemma4"
OLLAMA_QWEN = "qwen3.8:27b"
OLLAMA_HOST_DEFAULT = "http://localhost:11434"
# The context size config init's Ollama models ask Ollama to load, and so the size MindRoom fits history into.
_OLLAMA_CONTEXT_WINDOW = 32_768

LLAMA_CPP_GEMMA = "unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M"
LLAMA_CPP_QWEN = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"
LLAMA_CPP_BASE_URL_DEFAULT = "http://localhost:8080/v1"
LOCAL_OPENAI_API_KEY_DEFAULT = "sk-no-key-required"
LOCAL_QWEN_PRESET_NAME = "qwen3_8_27b"
LOCAL_QWEN_CONTEXT_WINDOW = 256_000
MEMORY_OLLAMA_LLM = OLLAMA_GEMMA

OPENAI_EMBEDDING_SMALL = "text-embedding-3-small"
OPENAI_EMBEDDING_LARGE = "text-embedding-3-large"
OPENROUTER_OPENAI_EMBEDDING_SMALL = f"openai/{OPENAI_EMBEDDING_SMALL}"
SENTENCE_TRANSFORMERS_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"

OPENAI_TRANSCRIPTION = "gpt-transcribe"
OPENROUTER_OPENAI_TRANSCRIPTION = f"openai/{OPENAI_TRANSCRIPTION}"
OPENAI_TTS = "gpt-realtime-2.1-mini"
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
            display_name="Claude Sonnet 5.5",
        ),
        "codex": ModelPreset("codex", _CODEX_GPT, _CODEX_CONTEXT_WINDOW, reasoning_effort="medium", display_name="Sol"),
        "github_copilot": ModelPreset("github_copilot", "auto", display_name="GitHub Copilot Auto"),
        "kimi": ModelPreset("kimi", _KIMI, 1_048_576),
        "llama_cpp": ModelPreset("llama_cpp", LLAMA_CPP_GEMMA, 128_000),
        "ollama": ModelPreset("ollama", OLLAMA_GEMMA, _OLLAMA_CONTEXT_WINDOW),
        "openai": ModelPreset("openai", _OPENAI_GPT, 1_050_000),
        "openrouter": ModelPreset("openrouter", _OPENROUTER_CLAUDE_SONNET, 1_000_000),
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
            ("openai_sol", ModelPreset("openai", OPENAI_GPT_SOL, 1_050_000)),
            ("openai_luna", ModelPreset("openai", OPENAI_GPT_LUNA, 1_050_000)),
        ),
        "openrouter": (
            ("astra", ModelPreset("openrouter", _OPENROUTER_OPENAI_GPT, 1_050_000)),
            ("sol", ModelPreset("openrouter", _OPENROUTER_OPENAI_SOL, 1_050_000)),
            ("luna", ModelPreset("openrouter", OPENROUTER_OPENAI_LUNA, 1_050_000)),
            ("fable", ModelPreset("openrouter", _OPENROUTER_CLAUDE_FABLE, 1_000_000)),
            ("opus", ModelPreset("openrouter", _OPENROUTER_CLAUDE_OPUS, 1_000_000)),
            ("haiku", ModelPreset("openrouter", _OPENROUTER_CLAUDE_HAIKU, 1_000_000)),
            ("gemini_hydrogen", ModelPreset("openrouter", _OPENROUTER_GEMINI_HYDROGEN, 1_048_576)),
            ("deepseek", ModelPreset("openrouter", _OPENROUTER_DEEPSEEK, 1_048_576)),
            ("glm", ModelPreset("openrouter", _OPENROUTER_GLM, 1_048_576)),
            ("kimi", ModelPreset("openrouter", _OPENROUTER_KIMI, 1_048_576)),
            ("tencent_hy4", ModelPreset("openrouter", _OPENROUTER_TENCENT_HY4, 1_048_576)),
            ("nemotron", ModelPreset("openrouter", _OPENROUTER_NEMOTRON, 1_048_576)),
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
                    display_name="Claude Opus 5.5",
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
                    OPENAI_GPT_LUNA,
                    _CODEX_CONTEXT_WINDOW,
                    reasoning_effort="low",
                    display_name="Luna",
                ),
            ),
        ),
        "llama_cpp": ((LOCAL_QWEN_PRESET_NAME, ModelPreset("llama_cpp", LLAMA_CPP_QWEN, LOCAL_QWEN_CONTEXT_WINDOW)),),
        "ollama": ((LOCAL_QWEN_PRESET_NAME, ModelPreset("ollama", OLLAMA_QWEN, _OLLAMA_CONTEXT_WINDOW)),),
    },
)

# Additional model that config init assigns to the router and thread summaries (with their one-shot tags).
CONFIG_INIT_HELPER_MODELS: Mapping[str, str] = MappingProxyType({"claude_code": "haiku", "codex": "luna"})

SAAS_MODEL_PRESETS: Mapping[str, ModelPreset] = MappingProxyType(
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
        "luna": ModelPreset("openrouter", OPENROUTER_OPENAI_LUNA, 1_050_000),
        "fable": ModelPreset("openrouter", _OPENROUTER_CLAUDE_FABLE, 1_000_000),
        "opus": ModelPreset("openrouter", _OPENROUTER_CLAUDE_OPUS, 1_000_000),
        "sonnet": ModelPreset("openrouter", _OPENROUTER_CLAUDE_SONNET, 1_000_000),
        "haiku": ModelPreset("openrouter", _OPENROUTER_CLAUDE_HAIKU, 1_000_000),
        "gemini_hydrogen": ModelPreset("openrouter", _OPENROUTER_GEMINI_HYDROGEN, 1_048_576),
        "deepseek": ModelPreset("openrouter", _OPENROUTER_DEEPSEEK, 1_048_576),
        "glm": ModelPreset("openrouter", _OPENROUTER_GLM, 1_048_576),
        "kimi": ModelPreset("openrouter", _OPENROUTER_KIMI, 1_048_576),
        "tencent_hy4": ModelPreset("openrouter", _OPENROUTER_TENCENT_HY4, 1_048_576),
        "nemotron": ModelPreset("openrouter", _OPENROUTER_NEMOTRON, 1_048_576),
    },
)

OPENAI_EMBEDDING_DIMENSIONS: Mapping[str, int] = MappingProxyType(
    {
        OPENAI_EMBEDDING_LARGE: 3072,
        OPENAI_EMBEDDING_SMALL: 1536,
    },
)


def llama_cpp_server_command(model_id: str) -> str:
    """Return the llama.cpp OpenAI-compatible server command for a Hugging Face GGUF ref."""
    return f"llama-server -hf {model_id} --host 127.0.0.1 --port 8080"
