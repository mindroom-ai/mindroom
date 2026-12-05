"""Names the Copilot runtime can call, with a reversible map for the offered tools."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from mindroom.llm.errors import ProviderError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.provider import ToolSpec

__all__ = ["tool_names", "wire_name"]

_NAME_LIMIT = 64
_HASH_LENGTH = 10
_INVALID = re.compile(r"[^a-zA-Z0-9_-]")


def wire_name(name: str) -> str:
    """Keep valid names; shorten and hash any name outside the runtime's ASCII limit."""
    if 1 <= len(name) <= _NAME_LIMIT and not _INVALID.search(name):
        return name
    prefix = _INVALID.sub("_", name)[: _NAME_LIMIT - _HASH_LENGTH - 1]
    digest = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:_HASH_LENGTH]
    return f"{prefix}_{digest}"


def tool_names(tools: Sequence[ToolSpec], provider: str) -> dict[str, str]:
    """Map each wire name back to its original, failing closed rather than aliasing calls."""
    names: dict[str, str] = {}
    for tool in tools:
        name = wire_name(tool.name)
        if name in names:
            msg = f"Copilot would call the tools {names[name]} and {tool.name} by one name, {name}."
            raise ProviderError(msg, provider=provider)
        names[name] = tool.name
    return names
