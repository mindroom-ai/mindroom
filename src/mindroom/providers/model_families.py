"""Parse model families and versions without importing any provider SDK."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ClaudeModel",
    "has_claude_model_marker",
    "is_bedrock_arn",
    "parse_claude_model",
    "parse_gemini_version",
    "parse_openai_gpt_version",
]

_CLAUDE_PREFIX = re.compile(r"(?:(?:[\w-]+\.)?anthropic\.|databricks-)?(?=claude-)")
_BEDROCK_ARN_PREFIX = r"arn:aws[\w-]*:bedrock:"
_BEDROCK_MODEL_ARN = re.compile(_BEDROCK_ARN_PREFIX + r"[^:]+:[^:]*:(?:foundation-model|inference-profile)/([^/]+)")
_CLAUDE_REVISION = re.compile(r"-v\d+(?::\d+)?$")
_CLAUDE_BRACKET_SUFFIX = re.compile(r"\[[^]]*\]$")
_CLAUDE_DATE = re.compile(r"-\d{8}$")
_CLAUDE_VERSION = re.compile(
    r"claude-(?:([a-z]+)-)?(\d+)(?:[.-](?!\d{8}(?:[^a-z0-9.]|$))(\d+))?+(?:-(haiku|sonnet|opus))?+(?=[^a-z0-9.]|$)",
)
_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?+(?=[-:@]|$)")
_GEMINI_VERSION = re.compile(
    r"(?:(?:projects/[^/]+/locations/[^/]+/)?publishers/google/models/|models/|google/)?"
    r"gemini-(?:(\d+)(?:\.(\d+))?+|(?P<helium>helium))(?:[.-]|$)",
)


@dataclass(frozen=True, slots=True)
class ClaudeModel:
    """The tier and release a Claude ID names."""

    tier: str | None
    version: tuple[int, int] | None
    is_mythos_preview: bool = False

    def released_since(self, default: tuple[int, int], **tier_floors: tuple[int, int]) -> bool:
        """Return whether this release is at or past its tier's floor; Mythos Preview names no version."""
        return self.version is not None and self.version >= tier_floors.get(self.tier or "", default)


def is_bedrock_arn(model_id: str) -> bool:
    """Return whether the ID is a Bedrock ARN in any AWS partition."""
    return re.match(_BEDROCK_ARN_PREFIX, model_id, re.IGNORECASE) is not None


def _fold_fixed_model_id(model_id: str) -> str | None:
    folded = model_id.lower()
    return None if "@preset/" in folded else folded


def _claude_name(model_id: str) -> str | None:
    if (folded := _fold_fixed_model_id(model_id)) is None:
        return None
    if folded.startswith("arn:"):
        # Unlike foundation models and system-defined profiles, application profile names are opaque.
        if (arn := _BEDROCK_MODEL_ARN.fullmatch(folded)) is None:
            return None
        name = arn[1]
    else:
        name = folded.rsplit("/", 1)[-1]
    prefix = _CLAUDE_PREFIX.match(name)
    return name[prefix.end() :] if prefix is not None else None


def has_claude_model_marker(model_id: str) -> bool:
    """Return whether the ID names Claude, even if it does not name a recognizable release."""
    return _claude_name(model_id) is not None


def parse_claude_model(model_id: str) -> ClaudeModel | None:
    """Read a Claude release behind a gateway path, Bedrock revision, or dated snapshot."""
    if (name := _claude_name(model_id)) is None:
        return None
    base = _CLAUDE_REVISION.sub("", name.split("@", 1)[0])
    core_id = _CLAUDE_DATE.sub("", _CLAUDE_BRACKET_SUFFIX.sub("", base.split(":", 1)[0]))
    if core_id == "claude-mythos-preview":
        return ClaudeModel("mythos", None, is_mythos_preview=True)
    if core_id == "claude-instant":
        return ClaudeModel("instant", (1, 0))  # The legacy claude-instant-v1 alias.
    if (match := _CLAUDE_VERSION.match(core_id)) is None:
        return None
    tier, major, minor, legacy_tier = match.groups()
    return ClaudeModel(tier or legacy_tier, (int(major), int(minor or 0)))


def _version(match: re.Match[str] | None) -> tuple[int, int] | None:
    return (int(match[1]), int(match[2] or 0)) if match is not None else None


def parse_openai_gpt_version(model_id: str) -> tuple[int, int] | None:
    """Read the GPT generation from a direct, fine-tuned, or OpenRouter model ID."""
    if (folded := _fold_fixed_model_id(model_id)) is None:
        return None
    return _version(_GPT_VERSION.match(folded.removeprefix("openai/").removeprefix("ft:")))


def parse_gemini_version(model_id: str) -> tuple[int, int] | None:
    """Read the Gemini generation from a model ID or Vertex resource path, not a floating alias."""
    if (folded := _fold_fixed_model_id(model_id)) is None:
        return None
    match = _GEMINI_VERSION.match(folded)
    # Helium succeeds Hydrogen and uses the Gemini 4 request schema.
    if match is not None and match["helium"]:
        return (4, 0)
    return _version(match)
