"""The ordinary memory provider for automatic graph facts and explicitly saved notes."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.plugin_api import (
    VOICE_PREFIX,
    MemoryAddResult,
    MemoryBackendUnavailableError,
    MemoryCallContext,
    MemoryCapabilities,
    MemoryEntrypointContext,
    MemoryNotFoundError,
    MemoryPolicyError,
    MemoryProvider,
    MemoryResult,
    MemorySearchOutcome,
    RuntimePaths,
)
from mindroom.plugin_graph import ScopedGraph, memory_state_root

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["create_memory_backend"]

# Match the host's model-facing time prefix when present; this is not proof of authored command provenance.
_TIME_PREFIX = re.compile(r"^\[(?:\d{4}-\d{2}-\d{2} )?\d{2}:\d{2} [^\]\n]+\](?:\s+|$)")
_MATRIX_MENTION = re.compile(r"^@[^\s:]+:[^\s]+\s+")
_WORD = re.compile(r"[^\W_]+")
_CREATE_NOTES = "CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, content TEXT NOT NULL UNIQUE)"


def _final_prompt(ctx: MemoryCallContext, messages: list[dict[str, str]]) -> str:
    if not messages or messages[-1].get("role") != "user":
        return ""
    text = _TIME_PREFIX.sub("", messages[-1]["content"].strip(), count=1)
    candidate = text.removeprefix(VOICE_PREFIX).lstrip()
    if ctx.agent_name is not None:
        names = sorted({ctx.agent_name, ctx.config.entity_display_name(ctx.agent_name)} - {""}, key=len, reverse=True)
        mention = "|".join(map(re.escape, names))
        candidate = re.sub(rf"^(?:@?(?:{mention})[:,]?\s+)+", "", candidate, count=1, flags=re.IGNORECASE)
    candidate = _MATRIX_MENTION.sub("", candidate, count=1)
    return "" if not candidate or candidate.startswith(("!", "/")) else text


def _rows(
    path: Path,
    statement: str,
    parameters: tuple[object, ...],
    *,
    create: bool,
    words: frozenset[str],
) -> list[MemoryResult]:
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        return []
    # The transaction (and UNIQUE constraint) coordinates independent instances, including across processes.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(_CREATE_NOTES)
        if words:
            db.create_function("matches", 1, lambda text: len(words.intersection(_WORD.findall(text.casefold()))))
        return [{"id": note_id, "memory": text} for note_id, text in db.execute(statement, parameters).fetchall()]


async def _notes(
    ctx: MemoryCallContext,
    statement: str,
    *parameters: object,
    create: bool = False,
    words: frozenset[str] = frozenset(),
) -> list[MemoryResult]:
    try:
        path = memory_state_root(ctx) / "graph-memory-notes.sqlite3"
        return await asyncio.to_thread(_rows, path, statement, parameters, create=create, words=words)
    except (OSError, sqlite3.Error):
        raise MemoryBackendUnavailableError from None


def _expose_notes(ctx: MemoryCallContext, notes: list[MemoryResult]) -> None:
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
            create=True,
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
            return MemorySearchOutcome([])
        try:
            notes = await _notes(
                ctx,
                "SELECT id, content FROM notes WHERE matches(content) > 0 ORDER BY matches(content) DESC, rowid LIMIT ?",
                limit,
                words=words,
            )
        except (MemoryPolicyError, MemoryBackendUnavailableError):
            if not recall:
                raise
            return MemorySearchOutcome([], "Graph memory could not be read; do not assume memory was checked.")
        _expose_notes(ctx, notes)
        remaining = limit - len(notes)
        if not editable and remaining:
            try:
                facts = await self._graph.search(ctx, query, limit=remaining)
            except (MemoryPolicyError, MemoryBackendUnavailableError):
                reason = (
                    "Learned graph facts could not be searched; do not assume they were checked"
                    if recall
                    else ("learned graph facts could not be searched")
                )
                return MemorySearchOutcome(notes, reason)
            for fact_id, text in facts[:remaining]:
                ctx.expose(f"fact:{fact_id}")
                notes.append({"memory": text})
        return MemorySearchOutcome(notes)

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
        if not await _notes(ctx, "UPDATE notes SET content = ? WHERE id = ? RETURNING id, content", content, memory_id):
            raise MemoryNotFoundError(memory_id)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        if not await _notes(ctx, "DELETE FROM notes WHERE id = ? RETURNING id, content", memory_id):
            raise MemoryNotFoundError(memory_id)

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        if prompt := _final_prompt(ctx, messages):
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
