"""Shared helpers for memory tests."""

from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING
from unittest.mock import patch

from mindroom.memory._policy import caller_memory_backend
from mindroom.memory.config import mem0_chroma_path
from mindroom.memory.contracts import MemoryCallContext
from tests.runtime_fixture_helpers import runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager, AbstractContextManager
    from pathlib import Path
    from unittest.mock import MagicMock

    from mindroom.config.main import Config
    from mindroom.memory.contracts import MemoryOperation
    from mindroom.memory.shared import MemoryResult


def memory_context(
    config: Config,
    caller: str | tuple[str, ...],
    operation: MemoryOperation,
    session_id: str | None = None,
) -> MemoryCallContext:
    """Construct a direct adapter call, independent of the facade's context builder."""
    return MemoryCallContext(
        backend=caller_memory_backend(config, caller),
        caller=caller,
        config=config,
        runtime_paths=runtime_paths_for(config),
        session_id=session_id,
        identity=None,
        operation=operation,
        requester_id=None,
        room_state_events_querier=None,
        scope=None,
    )


def patch_mem0_store(memory: object) -> AbstractContextManager[MagicMock]:
    """Use one fixed fake wherever the facade opens a Mem0 store."""
    return patch("mindroom.memory._backend.create_memory_instance", return_value=nullcontext(memory))


class MockTeamConfig:
    """Mock team configuration for tests."""

    def __init__(self, agents: list[str]) -> None:
        self.agents = agents


class FakeMem0ScopedMemory:
    """Small fake mem0 store used by backend tests."""

    def __init__(self, *, id_prefix: str = "mem") -> None:
        """Initialize a fake scoped store with deterministic IDs."""
        self._id_prefix = id_prefix
        self._entries: dict[str, MemoryResult] = {}
        self._next_id = 1

    async def add(
        self,
        messages: list[dict],
        *,
        user_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Store a memory entry derived from the last message."""
        memory_id = f"{self._id_prefix}-{self._next_id}"
        self._next_id += 1
        self._entries[memory_id] = {
            "id": memory_id,
            "memory": messages[-1]["content"],
            "user_id": user_id,
            "metadata": metadata,
        }

    async def get(self, memory_id: str) -> MemoryResult | None:
        """Return one stored memory by ID."""
        return self._entries.get(memory_id)

    async def get_all(
        self,
        *,
        filters: dict[str, object] | None = None,
        top_k: int = 100,
    ) -> dict[str, list[MemoryResult]]:
        """Return all stored memories for a scope."""
        user_id = filters.get("user_id") if filters is not None else None
        entries = [entry for entry in self._entries.values() if user_id is None or entry.get("user_id") == user_id]
        return {"results": entries[:top_k]}

    async def search(
        self,
        query: str,
        *,
        filters: dict[str, object] | None = None,
        top_k: int = 100,
        threshold: float = 0.1,
    ) -> dict[str, list[MemoryResult]]:
        """Return entries with a simple substring-based score; real scores are not modeled, so no threshold applies."""
        del threshold
        user_id = filters.get("user_id") if filters is not None else None
        lowered = query.lower()
        entries: list[MemoryResult] = []
        for entry in self._entries.values():
            if user_id is not None and entry.get("user_id") != user_id:
                continue
            memory_text = entry["memory"]
            if lowered.split()[0] not in memory_text.lower():
                continue
            entries.append(
                {
                    **entry,
                    "score": 1.0 if lowered in memory_text.lower() else 0.5,
                },
            )
        return {"results": entries[:top_k]}

    async def update(self, memory_id: str, content: str) -> None:
        """Update one stored memory entry."""
        self._entries[memory_id]["memory"] = content

    async def delete(self, memory_id: str) -> None:
        """Delete one stored memory entry."""
        self._entries.pop(memory_id, None)


def fake_mem0_stores() -> tuple[
    dict[Path, FakeMem0ScopedMemory],
    Callable[..., AbstractAsyncContextManager[FakeMem0ScopedMemory]],
]:
    """Return fake Mem0 stores by root, in opening order, and a factory that opens them like the real one."""
    stores: dict[Path, FakeMem0ScopedMemory] = {}

    @asynccontextmanager
    async def create_memory(
        store_root: Path,
        _config: Config,
        **_kwargs: object,
    ) -> AsyncIterator[FakeMem0ScopedMemory]:
        # A real store leaves its Chroma directory behind, which tells reads the store exists.
        mem0_chroma_path(store_root).mkdir(parents=True, exist_ok=True)
        yield stores.setdefault(store_root, FakeMem0ScopedMemory(id_prefix=f"mem{len(stores)}"))

    return stores, create_memory
