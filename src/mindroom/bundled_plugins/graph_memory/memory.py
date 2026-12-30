"""The ordinary memory provider for automatic graph facts and explicitly saved notes."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from contextlib import closing
from typing import Any, Literal
from uuid import uuid4

# A bundled provider uses the same public facade as an external provider.
from mindroom.plugin_api import (
    MemoryAddResult,  # privata: ignore
    MemoryBackendUnavailableError,  # privata: ignore
    MemoryCallContext,  # privata: ignore
    MemoryCapabilities,  # privata: ignore
    MemoryEntrypointContext,  # privata: ignore
    MemoryNotFoundError,  # privata: ignore
    MemoryProvider,  # privata: ignore
    MemoryResult,  # privata: ignore
    MemorySearchOutcome,  # privata: ignore
    RuntimePaths,  # privata: ignore
)
from mindroom.plugin_graph import GraphEmbeddingDeniedError, ScopedGraph, memory_state_root

__all__ = ["create_memory_backend"]

_WORD = re.compile(r"[^\W_]+")
_CREATE_NOTES = "CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, content TEXT NOT NULL UNIQUE)"
type _NoteMode = Literal["read", "write", "create"]


def _rows(
    ctx: MemoryCallContext,
    statement: str,
    parameters: tuple[object, ...],
    *,
    mode: _NoteMode,
    words: frozenset[str],
) -> list[MemoryResult]:
    path = memory_state_root(ctx) / "graph-memory-notes.sqlite3"
    if mode == "create":
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        return []
    # The transaction (and UNIQUE constraint) coordinates independent instances, including across processes.
    with closing(sqlite3.connect(path)) as db, db:
        if mode != "read":
            db.execute("BEGIN IMMEDIATE")
            memory_state_root(ctx)  # The writer lock may have outlasted the scope that admitted us.
        db.execute(_CREATE_NOTES)
        if words:
            db.create_function("matches", 1, lambda text: len(words.intersection(_WORD.findall(text.casefold()))))
        return [{"id": note_id, "memory": text} for note_id, text in db.execute(statement, parameters).fetchall()]


async def _notes(
    ctx: MemoryCallContext,
    statement: str,
    *parameters: object,
    mode: _NoteMode = "read",
    words: frozenset[str] = frozenset(),
) -> list[MemoryResult]:
    worker = asyncio.create_task(asyncio.to_thread(_rows, ctx, statement, parameters, mode=mode, words=words))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Keep the host's provider borrow until SQLite has committed or rolled back and closed.
        while not worker.done():
            try:
                await asyncio.wait((worker,))
            except asyncio.CancelledError:
                continue
        worker.exception()  # Cancellation remains the caller's outcome, even if the worker failed.
        raise
    except (OSError, sqlite3.Error):
        raise MemoryBackendUnavailableError from None


def _expose_notes(ctx: MemoryCallContext, notes: list[MemoryResult]) -> None:
    memory_state_root(ctx)
    for note in notes:
        ctx.expose(note["id"])


class _GraphMemory:
    context_label = "Graph memory"
    capabilities = MemoryCapabilities(stores_conversations=True)

    def __init__(self, graph: ScopedGraph) -> None:
        self._graph = graph

    async def add(
        self,
        ctx: MemoryCallContext,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryAddResult:
        del metadata  # Explicit notes store the supplied text, not turn provenance.
        if not content.strip():
            raise MemoryBackendUnavailableError
        inserted = await _notes(
            ctx,
            "INSERT INTO notes VALUES (?, ?) ON CONFLICT(content) DO NOTHING RETURNING id, content",
            f"note:{uuid4().hex}",
            content,
            mode="create",
        )
        return MemoryAddResult("created" if inserted else "duplicate")

    async def search(
        self,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,
        recall: bool = False,
    ) -> MemorySearchOutcome:
        if limit <= 0 or not (words := frozenset(_WORD.findall(query.casefold()))):
            memory_state_root(ctx)
            return MemorySearchOutcome([])
        notes = await _notes(
            ctx,
            "SELECT id, content FROM notes WHERE matches(content) > 0 ORDER BY matches(content) DESC, rowid LIMIT ?",
            limit,
            words=words,
        )
        facts: list[tuple[str, str]] = []
        reason = None
        if not editable:
            # Keep the notes only on a graph outage, never on a policy refusal.
            try:
                facts = await self._graph.search(ctx, query, limit=limit)
            except GraphEmbeddingDeniedError:
                if not recall:
                    raise
                return MemorySearchOutcome(
                    [],
                    "Graph memory recall was denied by embedding policy; do not assume stored memories were checked.",
                )
            except MemoryBackendUnavailableError:
                reason = (
                    "Learned graph facts could not be searched; do not assume they were checked."
                    if recall
                    else "Learned graph facts could not be searched."
                )
        if facts and limit > 1:
            notes = notes[: limit - 1]
        _expose_notes(ctx, notes)
        for fact_id, text in facts[: limit - len(notes)]:
            ctx.expose(f"fact:{fact_id}")
            notes.append({"memory": text})
        return MemorySearchOutcome(notes, reason)

    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        notes = await _notes(ctx, "SELECT id, content FROM notes ORDER BY rowid LIMIT ?", max(limit, 0))
        _expose_notes(ctx, notes)
        return notes

    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        notes = await _notes(ctx, "SELECT id, content FROM notes WHERE id = ?", memory_id)
        _expose_notes(ctx, notes)
        return notes[0] if notes else None

    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        if not content.strip():
            raise MemoryBackendUnavailableError
        if not await _notes(
            ctx,
            "UPDATE notes SET content = ? WHERE id = ? RETURNING id, content",
            content,
            memory_id,
            mode="write",
        ):
            raise MemoryNotFoundError(memory_id)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        if not await _notes(
            ctx,
            "DELETE FROM notes WHERE id = ? RETURNING id, content",
            memory_id,
            mode="write",
        ):
            raise MemoryNotFoundError(memory_id)

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        if not messages or messages[-1].get("role") != "user":
            return
        prompt = messages[-1]["content"]
        if prompt.strip():
            await self._graph.ingest(ctx, prompt)

    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:
        del ctx
        return MemoryEntrypointContext()

    async def aclose(self) -> None:
        await self._graph.aclose()


async def create_memory_backend(settings: dict[str, Any], runtime_paths: RuntimePaths) -> MemoryProvider:
    """Return a provider without opening storage or importing the optional graph dependencies."""
    del settings
    return _GraphMemory(ScopedGraph(runtime_paths))
