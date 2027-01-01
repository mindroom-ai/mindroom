"""The built-in provider: scoped recall, direct edits, and additive fact extraction."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from functools import partial
from importlib.resources import files
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, field_validator

from mindroom.agent_loop.helper import complete_prompt_with_failed_usage
from mindroom.ai_policy import AIPolicyError, require_memory_llm_allowed, require_vector_embedder_allowed
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.health_state import capture_embedder_health_recorder
from mindroom.helper_usage import HelperUsageOwner, get_helper_usage_owner, record_helper_usage, record_system_usage
from mindroom.logging_config import get_logger
from mindroom.memory_scope_ids import agent_scope_user_id
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.timing import timed
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.workspaces import confined_directory_path

from ._policy import team_memory_root, team_user_id, team_user_ids
from .config import LegacyMemoryLLMBindingError, memory_model_config, open_memory_embedder, vector_collection_name
from .contracts import MemoryAddResult, MemoryCapabilities
from .shared import MemoryEntrypointContext, MemoryNotFoundError, MemorySearchOutcome
from .vector_store import VectorStore, encode_vector, ensure_vector_dependencies, vector_memory_path

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.embeddings.base import EmbeddingPurpose
    from mindroom.embeddings.health_state import EmbedderHealthRecorder
    from mindroom.llm.usage import HelperUsage

    from .contracts import MemoryCallContext
    from .shared import MemoryResult

__all__ = ["VectorMemoryBackend"]

logger = get_logger(__name__)
_RESERVED_METADATA_KEYS = frozenset(
    {
        "id",
        "user_id",
        "agent_id",
        "run_id",
        "actor_id",
        "scope",
        "data",
        "hash",
        "created_at",
        "updated_at",
    },
)

# Verbatim ADDITIVE_EXTRACTION_PROMPT from Mem0 2.2.1; see the bundled _mem0_LICENSE.txt.
_EXTRACTION_INSTRUCTIONS = files("mindroom.memory").joinpath("_mem0_2_2_1_extraction.txt").read_text(encoding="utf-8")


class _ExtractedFact(BaseModel):
    model_config = ConfigDict(strict=True)

    text: str = Field(min_length=1)
    # Advertise the supported fields to schema-enforcing providers without letting optional metadata reject facts.
    id: SkipValidation[str | None] = None
    attributed_to: SkipValidation[str | None] = None
    linked_memory_ids: SkipValidation[list[str] | None] = None

    @field_validator("text")
    @classmethod
    def _nonblank_text(cls, text: str) -> str:
        """Keep the nonblank check local; older Ollama servers reject unanchored schema patterns."""
        if not text.strip():
            msg = "Extracted fact text must not be blank"
            raise ValueError(msg)
        return text


class _ExtractedFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    memory: list[_ExtractedFact]


# Adapted from Mem0 2.2.1 (https://github.com/mem0ai/mem0), Copyright 2023 Taranjeet Singh,
# Apache License 2.0; modified by MindRoom for scoped native storage (see _mem0_LICENSE.txt).
def _extraction_prompt(existing: list[str], recent: list[dict[str, str]], messages: list[dict[str, str]]) -> str:
    def role_line(message: dict[str, str], *, historical: bool = False) -> str:
        content = message["content"]
        if historical and len(content) > 300:
            content = f"{content[:300]}..."
        speaker = message.get("speaker")
        return f"{message['role']}: {f'{speaker}: ' if speaker else ''}{content}\n"

    history = "".join(role_line(message, historical=True) for message in recent if message["content"])
    nearest = json.dumps([{"id": str(i), "text": text} for i, text in enumerate(existing)], ensure_ascii=False)
    new = "".join(role_line(message) for message in messages)
    today = datetime.now(UTC).date().isoformat()
    return (
        f"## Summary\n\n\n## Last k Messages\n{history}\n\n"
        f"## Recently Extracted Memories\n[]\n\n## Existing Memories\n{nearest}\n\n"
        f"## New Messages\n{new}\n\n## Observation Date\n{today}\n\n## Current Date\n{today}\n\n# Output:"
    )


def _own_store(ctx: MemoryCallContext) -> VectorStore:
    assert ctx.agent_name is not None
    root = resolve_agent_storage(ctx.agent_name, ctx.config, ctx.runtime_paths, ctx.identity).state_root
    return VectorStore(
        vector_memory_path(root),
        vector_collection_name(ctx.config),
        (agent_scope_user_id(ctx.agent_name),),
    )


def _team_store(ctx: MemoryCallContext, scopes: tuple[str, ...]) -> VectorStore:
    base = ctx.runtime_paths.storage_root
    root = confined_directory_path(
        base,
        team_memory_root(ctx.runtime_paths).relative_to(base),
        field_name="Team memory root",
    )
    return VectorStore(vector_memory_path(root), vector_collection_name(ctx.config), scopes)


def _visible_stores(ctx: MemoryCallContext) -> list[VectorStore]:
    assert ctx.agent_name is not None
    stores = [_own_store(ctx)]
    if scopes := team_user_ids(ctx.agent_name, ctx.config):
        stores.append(_team_store(ctx, tuple(scopes)))
    return stores


async def _find(ctx: MemoryCallContext, memory_id: str) -> tuple[VectorStore, MemoryResult] | None:
    require_vector_embedder_allowed(ctx.config, live_runtime_config())
    for store in _visible_stores(ctx):
        if (result := await run_blocking_until_complete(store.get, memory_id)) is not None:
            return store, result
    return None


def _check_cancellation() -> None:
    if (task := asyncio.current_task()) is not None and task.cancelling():
        raise asyncio.CancelledError


def _validate_limit(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        msg = "limit must be a non-negative integer"
        raise ValueError(msg)


async def _embeddings(
    ctx: MemoryCallContext,
    texts: Sequence[str],
    purpose: EmbeddingPurpose,
    health: EmbedderHealthRecorder,
) -> list[bytes]:
    def check_policy() -> None:
        _check_cancellation()
        require_vector_embedder_allowed(ctx.config, live_runtime_config())

    check_policy()
    try:
        # Dependency setup can finish under its own locks without holding up a cancelled turn.
        await asyncio.to_thread(ensure_vector_dependencies, ctx.runtime_paths)
        if ctx.config.memory.embedder.provider == "openai":
            texts = [text.replace("\n", " ") for text in texts]
        async with open_memory_embedder(ctx.config, ctx.runtime_paths, before_request=check_policy) as embedder:
            check_policy()
            vectors = await embedder.aembed(texts, purpose=purpose)
        if len(vectors) != len(texts):
            msg = f"embedder returned {len(vectors)} embeddings for {len(texts)} inputs"
            raise EmbedderRequestError(msg, kind="cardinality")  # noqa: TRY301 - the health recorder owns this failure
        encoded = await run_blocking_until_complete(lambda: [encode_vector(vector) for vector in vectors])
    except EmbedderRequestError as exc:
        health.record(str(exc))
        raise exc from None
    health.record(None)
    return encoded


async def _store_call[T, *Ts](
    health: EmbedderHealthRecorder,
    call: Callable[[*Ts], T],
    /,
    *args: *Ts,
) -> T:
    try:
        return await run_blocking_until_complete(call, *args)
    except EmbedderRequestError as exc:
        health.record(str(exc))
        raise exc from None


async def _record_usage(ctx: MemoryCallContext, usage: HelperUsage, owner: HelperUsageOwner | None) -> None:
    try:
        if owner is None:
            await record_system_usage(
                usage,
                runtime_paths=ctx.runtime_paths,
                kind="memory_extraction",
                config=ctx.config,
            )
        else:
            await record_helper_usage(usage, owner=owner, kind="memory_extraction", requester_id=ctx.requester_id)
    except Exception:
        logger.exception("Memory extraction usage could not be recorded")


async def _extract(
    ctx: MemoryCallContext,
    store: VectorStore,
    messages: list[dict[str, str]],
    metadata: dict[str, Any],
    owner: HelperUsageOwner | None,
) -> MemoryAddResult | None:
    from mindroom.providers.registry import open_extraction_provider  # noqa: PLC0415 - only writes need a model

    require_memory_llm_allowed(ctx.config, live=live_runtime_config())
    model_config = memory_model_config(ctx.config, ctx.runtime_paths)
    # Match the released lookup format without spending embedding tokens on speaker labels or JSON syntax.
    lookup = "".join(f"{message['role']}: {message['content']}\n" for message in messages)
    health = capture_embedder_health_recorder(ctx.config)
    usage: list[HelperUsage] = []
    try:
        (query,) = await _embeddings(ctx, [lookup], "query", health)
        existing, recent = await _store_call(health, store.extraction_context, query)
        prompt = _extraction_prompt(existing, recent, messages)
        _check_cancellation()
        async with open_extraction_provider(model_config, ctx.config, ctx.runtime_paths) as model:
            result = await complete_prompt_with_failed_usage(
                model,
                prompt,
                system_prompt=_EXTRACTION_INSTRUCTIONS,
                schema=_ExtractedFacts,
                on_failed_usage=usage.append,
                repair_json=False,
            )
            usage.append(result.usage)
        if not isinstance(result.content, _ExtractedFacts) or result.stop_reason not in {"end", "tool_use"}:
            msg = "Memory extraction returned invalid or incomplete facts"
            raise ValueError(msg)
        _check_cancellation()
        facts: dict[str, dict[str, Any]] = {}
        for fact in result.content.memory:
            speaker = fact.attributed_to
            facts.setdefault(
                fact.text,
                {**metadata, "attributed_to": speaker} if isinstance(speaker, str) and speaker else metadata,
            )
        vectors = await _embeddings(ctx, list(facts), "document", health) if facts else []
        _check_cancellation()
        records = {text: (vector, facts[text]) for text, vector in zip(facts, vectors, strict=True)}
        count = await _store_call(health, store.add, records, messages)
    finally:
        for spent in usage:
            await run_coroutine_until_complete(_record_usage(ctx, spent, owner))
    if count:
        return MemoryAddResult("created")
    return MemoryAddResult("duplicate") if facts else None


class VectorMemoryBackend:
    """One vector provider, with no resources retained between operations."""

    context_label: ClassVar[str] = "agent"
    capabilities: ClassVar[MemoryCapabilities] = MemoryCapabilities(stores_conversations=True)

    async def add(
        self,
        ctx: MemoryCallContext,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryAddResult | None:
        """Extract one or more new facts into the agent's own scope."""
        safe = {key: value for key, value in (metadata or {}).items() if key not in _RESERVED_METADATA_KEYS}
        safe["agent"] = ctx.agent_name
        return await _extract(
            ctx,
            _own_store(ctx),
            [{"role": "user", "content": content}],
            safe,
            get_helper_usage_owner(),
        )

    @timed("system_prompt_assembly.memory_search.vector_backend")
    async def search(
        self,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,  # noqa: ARG002 - every visible ID is editable
        recall: bool = False,  # noqa: ARG002 - automatic recall takes the same top hits
    ) -> MemorySearchOutcome:
        """Embed once, then rank the agent's and its teams' hits on the same score scale."""
        _validate_limit(limit)
        health = capture_embedder_health_recorder(ctx.config)
        results: list[MemoryResult] = []
        degraded_reason = None
        try:
            (vector,) = await _embeddings(ctx, [query], "query", health)
            for store in _visible_stores(ctx):
                results.extend(await _store_call(health, store.search, vector, limit))
        except AIPolicyError as exc:
            return MemorySearchOutcome([], str(exc))
        except EmbedderRequestError as exc:
            degraded_reason = str(exc)
        hits = sorted(results, key=lambda row: (-row["score"], row["id"]))[:limit]
        return MemorySearchOutcome(hits, degraded_reason)

    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        """List only the agent's own scope."""
        _validate_limit(limit)
        require_vector_embedder_allowed(ctx.config, live_runtime_config())
        return await run_blocking_until_complete(_own_store(ctx).list_all, limit)

    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        """Return one visible fact by ID."""
        found = await _find(ctx, memory_id)
        return found[1] if found is not None else None

    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        """Embed and replace just one visible fact, without extraction."""
        health = capture_embedder_health_recorder(ctx.config)
        if (found := await _find(ctx, memory_id)) is None:
            raise MemoryNotFoundError(memory_id)
        (vector,) = await _embeddings(ctx, [content], "document", health)
        _check_cancellation()
        if not await _store_call(health, found[0].update, memory_id, content, vector):
            raise MemoryNotFoundError(memory_id)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        """Delete only the selected visible fact."""
        if (found := await _find(ctx, memory_id)) is None:
            raise MemoryNotFoundError(memory_id)
        require_vector_embedder_allowed(ctx.config, live_runtime_config())
        _check_cancellation()
        if not await run_blocking_until_complete(found[0].delete, memory_id):
            raise MemoryNotFoundError(memory_id)

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        """Extract one completed turn, once for the agent or team that answered it."""
        caller = ctx.caller
        metadata: dict[str, Any] = {"type": "conversation", "session_id": ctx.session_id}
        owner = None
        if isinstance(caller, str):
            store = _own_store(ctx)
            metadata["agent"] = caller
            if ctx.session_id is not None:
                owner = HelperUsageOwner(
                    storage_factory=partial(
                        create_session_storage,
                        caller,
                        ctx.config,
                        ctx.runtime_paths,
                        execution_identity=ctx.identity,
                    ),
                    session_id=ctx.session_id,
                )
        else:
            store = _team_store(ctx, (team_user_id(caller),))
            metadata.update(is_team=True, team_members=list(caller))
        try:
            await _extract(ctx, store, messages, metadata, owner)
        except AIPolicyError:
            return
        except LegacyMemoryLLMBindingError as exc:
            logger.warning("Memory extraction configuration needs updating", detail=str(exc), agent=ctx.agent_name)
        except Exception as exc:
            logger.warning("Failed to add memory", error_type=type(exc).__name__, agent=ctx.agent_name)

    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:
        """Vector memory has no curated entrypoint."""
        del ctx
        return MemoryEntrypointContext()

    async def aclose(self) -> None:
        """Every operation closes its own resources before returning."""
