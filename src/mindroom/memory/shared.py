"""Shared memory types and constants."""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, TypedDict
from uuid import uuid4

if TYPE_CHECKING:
    from asyncio import AbstractEventLoop
    from pathlib import Path

__all__ = [
    "FILE_MEMORY_DAILY_DIR",
    "FILE_MEMORY_ENTRYPOINT",
    "FILE_MEMORY_ENTRYPOINT_HEADER",
    "FILE_MEMORY_ENTRY_PATTERN",
    "FILE_MEMORY_PATH_ID_PATTERN",
    "MemoryEntrypointContext",
    "MemoryNotFoundError",
    "MemoryResult",
    "MemorySearchOutcome",
    "ScopedMemoryCrud",
    "daily_memory_refresh_loop",
    "new_memory_id",
]


class MemoryResult(TypedDict, total=False):
    """Type for memory search results from the configured backend."""

    id: str
    memory: str
    hash: str
    metadata: dict[str, Any] | None
    score: float
    created_at: str
    updated_at: str | None
    user_id: str


class ScopedMemoryCrud(Protocol):
    """Minimal protocol for mem0 CRUD operations used by this package."""

    async def add(
        self,
        messages: list[dict],
        *,
        user_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> object:
        """Persist messages for a scoped memory user ID."""

    async def get(self, memory_id: str) -> dict[str, Any] | None:
        """Return the memory payload for a given memory ID."""

    async def get_all(
        self,
        *,
        filters: dict[str, object] | None = None,
        top_k: int = 100,
    ) -> dict[str, list[MemoryResult]]:
        """List memories for one scoped user ID."""

    async def update(self, memory_id: str, text: str) -> object:
        """Update one memory by its backend-native ID."""

    async def delete(self, memory_id: str) -> object:
        """Delete one memory by its backend-native ID."""

    async def search(
        self,
        query: str,
        *,
        filters: dict[str, object] | None = None,
        top_k: int = 100,
        threshold: float = 0.1,
    ) -> dict[str, list[MemoryResult]] | list[MemoryResult]:
        """Search memories for one scoped user ID, dropping hits that score below ``threshold``."""


@dataclass(frozen=True)
class MemorySearchOutcome:
    """One memory search's results plus its semantic-degradation state.

    ``degraded_reason`` carries the safe classified failure detail when all or
    part of the semantic path was unavailable. Results may hold keyword
    fallback matches or semantic matches from healthy scopes; it stays ``None``
    for a healthy search, including a healthy empty one.
    """

    results: list[MemoryResult]
    degraded_reason: str | None = None


class MemoryNotFoundError(ValueError):
    """Raised when a memory ID does not exist in the caller's allowed scope."""

    def __init__(self, memory_id: str) -> None:
        super().__init__(f"No memory found with id={memory_id}")


@dataclass(frozen=True)
class MemoryEntrypointContext:
    """One agent's memory entrypoint, whole; the preamble cuts what it inlines to ``defaults.max_preload_file_chars``."""

    source_path: Path | None = None
    # The file's text as read, at most its first 1 MiB, which the preload is cut from.
    text: str = ""


FILE_MEMORY_ENTRYPOINT = "MEMORY.md"
FILE_MEMORY_ENTRYPOINT_HEADER = "# Memory"
FILE_MEMORY_DAILY_DIR = "memory"
# Lock in the last non-whitespace character on the line. For an all-whitespace
# body, the old lazy group captured the last character other than a newline.
FILE_MEMORY_ENTRY_PATTERN = re.compile(
    r"^- \[id=(?P<id>[^\]]++)\]\s*(?P<memory>(?=\S)(?>.*\S)|[^\n](?=\n*+\Z))\s*+\Z",
)
FILE_MEMORY_PATH_ID_PATTERN = re.compile(r"^file:(?P<path>[^:]+):(?P<line>\d+)$")

# An off-loop daily append uses its caller's loop to schedule semantic refresh.
daily_memory_refresh_loop: ContextVar[AbstractEventLoop | None] = ContextVar("daily_memory_refresh_loop", default=None)


def new_memory_id() -> str:
    """Return a timestamped unique memory ID."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    return f"m_{timestamp}_{uuid4().hex[:8]}"
