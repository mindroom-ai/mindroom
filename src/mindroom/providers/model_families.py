"""Parse model families and versions without importing any provider SDK."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ClaudeModel",
    "has_claude_model_marker",
    "parse_claude_model",
    "parse_gemini_version",
    "parse_openai_gpt_version",
]

_CLAUDE_PREFIX = re.compile(r"(?:(?:[\w-]+\.)?anthropic\.|databricks-)?(?=claude-)")
_CLAUDE_REVISION = re.compile(r"-v\d+(?::\d+)?$")
_CLAUDE_DATE = re.compile(r"-\d{8}$")
_CLAUDE_VERSION = re.compile(r"claude-(?:([a-z]+)-)?(\d+)(?:[.-](\d+))?(?:-(haiku|sonnet|opus))?(?=[-:]|$)")
_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?(?=[-:@]|$)")
_GEMINI_VERSION = re.compile(
    r"(?:(?:projects/[^/]+/locations/[^/]+/)?publishers/google/models/|models/|google/)?"
    r"gemini-(\d+)(?:\.(\d+))?(?:[.-]|$)",
)


@dataclass(frozen=True, slots=True)
class ClaudeModel:
    """A normalized Claude ID and the tier and release it names."""

    tier: str | None
    version: tuple[int, int] | None
    core_id: str
    is_mythos_preview: bool = False


def _claude_name(model_id: str) -> str | None:
    folded = model_id.lower()
    # Even a profile name that looks like a Claude ID does not identify the model it serves.
    if folded.startswith("arn:"):
        return None
    namespace, _, name = folded.rpartition("/")
    prefix = _CLAUDE_PREFIX.match(name)
    if prefix is None or (
        not prefix.end() and namespace and namespace.rsplit("/", 1)[-1] not in {"anthropic", "~anthropic", "models"}
    ):
        return None
    return name[prefix.end() :]


def has_claude_model_marker(model_id: str) -> bool:
    """Return whether the ID names Claude, even if it does not name a recognizable release."""
    return _claude_name(model_id) is not None


def parse_claude_model(model_id: str) -> ClaudeModel | None:
    """Read a Claude release behind a gateway path, Bedrock revision, or dated snapshot."""
    if (name := _claude_name(model_id)) is None:
        return None
    core_id = _CLAUDE_DATE.sub("", _CLAUDE_REVISION.sub("", name.split("@", 1)[0]))
    if core_id == "claude-mythos-preview":
        return ClaudeModel("mythos", None, core_id, is_mythos_preview=True)
    if core_id == "claude-instant":
        return ClaudeModel("instant", (1, 0), core_id)  # The legacy claude-instant-v1 alias.
    if (match := _CLAUDE_VERSION.match(core_id)) is None:
        return None
    tier, major, minor, legacy_tier = match.groups()
    return ClaudeModel(tier or legacy_tier, (int(major), int(minor or 0)), core_id.replace(".", "-"))


def _version(match: re.Match[str] | None) -> tuple[int, int] | None:
    return (int(match[1]), int(match[2] or 0)) if match is not None else None


def parse_openai_gpt_version(model_id: str) -> tuple[int, int] | None:
    """Read the GPT major and minor generation from a direct or OpenRouter model ID."""
    return _version(_GPT_VERSION.match(model_id.lower().removeprefix("openai/")))


def parse_gemini_version(model_id: str) -> tuple[int, int] | None:
    """Read the Gemini generation from a model ID or Vertex resource path, not a floating alias."""
    return _version(_GEMINI_VERSION.match(model_id.lower()))
