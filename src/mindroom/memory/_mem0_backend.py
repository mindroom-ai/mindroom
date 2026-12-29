"""Mem0-backed memory implementation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

from mindroom.ai_policy import AIPolicyError
from mindroom.embeddings.errors import EmbedderRequestError, classified_embedder_error
from mindroom.embeddings.health_state import (
    EmbedderHealthRecorder,
    capture_embedder_health_recorder,
)
from mindroom.helper_usage import HelperUsageOwner, get_helper_usage_owner, record_helper_usage, record_system_usage
from mindroom.logging_config import get_logger
from mindroom.memory_scope_ids import agent_scope_user_id
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.timing import timed

from ._mem0_usage import counted_mem0_usage, mem0_usage
from ._policy import MemoryScope, team_memory_root, team_user_id, team_user_ids
from .config import mem0_store_exists, recorded_embedder_failures
from .contracts import MemoryAddResult, MemoryCapabilities
from .shared import (
    MemoryEntrypointContext,
    MemoryNotFoundError,
    MemoryResult,
    MemorySearchOutcome,
    ScopedMemoryCrud,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.usage import RequestUsage

    from .contracts import MemoryCallContext

__all__ = ["Mem0MemoryBackend"]

_MemoryFactory = Callable[..., Awaitable[ScopedMemoryCrud]]

logger = get_logger(__name__)

# Mem0 scores a Chroma hit 1 / (1 + d), where d is the squared L2 distance its collections use, and drops hits below
# the threshold. A search keeps the memories with d <= 1.8, which for unit-length embeddings (d = 2 - 2 * cosine) are
# those with cosine similarity of at least 0.1; Mem0's default threshold of 0.1 would keep every unit-length hit.
_MIN_COSINE_SIMILARITY = 0.1
_MEM0_SEARCH_THRESHOLD = 1 / (1 + 2 * (1 - _MIN_COSINE_SIMILARITY))


def _record_classified_embedder_failure(
    exc: BaseException,
    health_recorder: EmbedderHealthRecorder,
) -> str | None:
    detail = classified_embedder_error(exc)
    if detail is not None:
        health_recorder.record(detail)
    return detail


async def _run_mem0_embedder_mutation(
    operation: Callable[[], Awaitable[None]],
    health_recorder: EmbedderHealthRecorder,
) -> None:
    """Run a Mem0 write, recording a classified embedder failure as embedder health and raising it alone.

    A raw provider failure, such as one from Mem0's memory model, propagates as raised and records no embedder health.
    """
    try:
        await operation()
    except EmbedderRequestError as error:
        health_recorder.record(str(error))
        # Raise the classified error itself, so it keeps its retry judgment, without the raw provider exception.
        raise error from None
    health_recorder.record(None)


async def _strict_mem0_add(
    memory: ScopedMemoryCrud,
    messages: list[dict[str, str]],
    *,
    user_id: str,
    metadata: dict[str, object],
) -> None:
    """Add through Mem0 and raise the add's first embedding failure, which Mem0 may have caught."""
    with recorded_embedder_failures() as failures:
        await memory.add(messages, user_id=user_id, metadata=metadata)
    if failures:
        raise failures[0]


def _mem0_results(payload: object) -> list[MemoryResult]:
    if isinstance(payload, dict):
        payload_dict = cast("dict[str, object]", payload)
        results = payload_dict.get("results")
        if isinstance(results, list):
            return cast("list[MemoryResult]", results)
    return []


@dataclass(frozen=True)
class _Mem0Store:
    """One Mem0 store and the scopes in it an agent reads."""

    root: Path
    user_ids: tuple[str, ...]


@timed("system_prompt_assembly.memory_search.mem0.store_search")
async def _search_mem0_store(
    store: _Mem0Store,
    query: str,
    ctx: MemoryCallContext,
    create_memory: _MemoryFactory,
    limit: int,
    results: list[MemoryResult],
) -> None:
    """Build one store and add each of its scopes' hits to ``results``; the store, and a local model it loaded, go after."""
    memory = await create_memory(store.root, ctx.config, runtime_paths=ctx.runtime_paths, needs_llm=False)
    for user_id in store.user_ids:
        payload = await memory.search(
            query,
            filters={"user_id": user_id},
            top_k=limit,
            threshold=_MEM0_SEARCH_THRESHOLD,
        )
        results.extend(_mem0_results(payload))


def _agent_scope(ctx: MemoryCallContext) -> MemoryScope:
    assert ctx.agent_name is not None
    storage = resolve_agent_storage(ctx.agent_name, ctx.config, ctx.runtime_paths, ctx.identity)
    return MemoryScope(agent_scope_user_id(ctx.agent_name), storage.state_root)


def _visible_stores(ctx: MemoryCallContext) -> list[_Mem0Store]:
    """Return the agent's store, then the team store with the agent's teams' scopes, unless none is written yet."""
    assert ctx.agent_name is not None
    agent_scope = _agent_scope(ctx)
    stores = [_Mem0Store(agent_scope.root, (agent_scope.user_id,))]
    team_root = team_memory_root(ctx.runtime_paths)
    # Reads never create the team store.
    if (team_ids := team_user_ids(ctx.agent_name, ctx.config)) and mem0_store_exists(team_root):
        stores.append(_Mem0Store(team_root, tuple(team_ids)))
    return stores


async def _record_extraction_usage(
    runtime_paths: RuntimePaths,
    calls: list[RequestUsage],
    owner: HelperUsageOwner | None,
    requester_id: str | None,
) -> None:
    """Count Mem0's extraction tokens toward the conversation, or as internal work, which names no requester."""
    if (usage := mem0_usage(calls)) is None:
        return
    try:
        if owner is None:
            await record_system_usage(usage, runtime_paths=runtime_paths, kind="memory_extraction")
        else:
            await record_helper_usage(usage, owner=owner, kind="memory_extraction", requester_id=requester_id)
    except Exception:
        # Recording follows the memory write, which it must neither fail nor, after a failed write, replace.
        logger.exception("Memory extraction usage could not be recorded")


@dataclass(frozen=True)
class Mem0MemoryBackend:
    """Mem0-backed adapter implementing the shared memory backend surface."""

    create_memory: _MemoryFactory
    context_label: ClassVar[str] = "agent"
    capabilities: ClassVar[MemoryCapabilities] = MemoryCapabilities(stores_conversations=True)

    async def _find(self, ctx: MemoryCallContext, memory_id: str) -> tuple[ScopedMemoryCrud, MemoryResult] | None:
        """Return the store holding one memory of a scope the agent reads, with that memory."""
        for store in _visible_stores(ctx):
            memory = await self.create_memory(store.root, ctx.config, runtime_paths=ctx.runtime_paths, needs_llm=False)
            result = await memory.get(memory_id)
            if isinstance(result, dict) and result.get("user_id") in store.user_ids:
                return memory, cast("MemoryResult", result)
            del memory  # Release this store's embedder before opening the next one.
        return None

    async def add(
        self,
        ctx: MemoryCallContext,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryAddResult:
        """Add one mem0 memory for an agent scope."""
        scope = _agent_scope(ctx)
        metadata = dict(metadata or {})
        metadata["agent"] = ctx.agent_name
        messages = [{"role": "user", "content": content}]
        health_recorder = capture_embedder_health_recorder()

        async def add_memory() -> None:
            memory = await self.create_memory(scope.root, ctx.config, runtime_paths=ctx.runtime_paths)
            await _strict_mem0_add(memory, messages, user_id=scope.user_id, metadata=metadata)

        with counted_mem0_usage() as calls:
            try:
                await _run_mem0_embedder_mutation(add_memory, health_recorder)
            finally:
                # Extraction tokens are spent even when storing the extracted facts fails afterwards.
                # The reply running the memory tool, or the call whose transcript this is, binds the owner.
                await _record_extraction_usage(ctx.runtime_paths, calls, get_helper_usage_owner(), ctx.requester_id)
        logger.info("Memory added", agent=ctx.agent_name)
        return MemoryAddResult("created")

    @timed("system_prompt_assembly.memory_search.mem0_backend")
    async def search(
        self,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,  # noqa: ARG002 - every mem0 ID is editable
        recall: bool = False,  # noqa: ARG002 - the per-turn recall keeps Mem0's top hits
    ) -> MemorySearchOutcome:
        """Search mem0 memories visible to an agent: its own store, then its teams' scopes in the one team store.

        Mem0 builds its own internal embedder, so passive health recording in
        MindRoom's embedder never sees this traffic: the backend records the
        outcome itself. Mem0's search embeds the query without swallowing
        (verified against mem0ai 2.2.1), so a completed search proves the
        embedder round-tripped and a propagated provider error classifies
        into a degraded outcome instead of raising. Policy denials also degrade
        the result, without recording a provider health failure. Every scope's search embeds
        the query with the same embedder, so the first failure ends the search
        with the hits found so far. The two stores are searched one at a time,
        each released before the next is built, because each Mem0 instance builds
        its own embedder, which for a local model is a full copy of that model.
        """
        health_recorder = capture_embedder_health_recorder()
        results: list[MemoryResult] = []
        degraded_reason: str | None = None
        for store in _visible_stores(ctx):
            try:
                await _search_mem0_store(store, query, ctx, self.create_memory, limit, results)
            except AIPolicyError as exc:
                degraded_reason = str(exc)
                break
            except Exception as exc:
                if (degraded_reason := _record_classified_embedder_failure(exc, health_recorder)) is None:
                    raise
                logger.warning(
                    "Mem0 memory search degraded by embedder failure",
                    agent=ctx.agent_name,
                    store=str(store.root),
                    error=degraded_reason,
                )
                break
        else:
            health_recorder.record(None)
        logger.debug("Total memories found", count=len(results), agent=ctx.agent_name)
        # Every scope's store uses one embedder and score scale, so the limit keeps the best hits of any scope.
        results.sort(key=lambda result: result.get("score", 0.0), reverse=True)
        return MemorySearchOutcome(results=results[:limit], degraded_reason=degraded_reason)

    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        """List mem0 memories stored for an agent."""
        scope = _agent_scope(ctx)
        memory = await self.create_memory(scope.root, ctx.config, runtime_paths=ctx.runtime_paths, needs_llm=False)
        return _mem0_results(await memory.get_all(filters={"user_id": scope.user_id}, top_k=limit))

    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        """Return one mem0 memory of a scope the agent reads."""
        found = await self._find(ctx, memory_id)
        return found[1] if found is not None else None

    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        """Update one mem0 memory of a scope the agent reads."""
        health_recorder = capture_embedder_health_recorder()

        async def update_memory() -> None:
            if (found := await self._find(ctx, memory_id)) is None:
                raise MemoryNotFoundError(memory_id)
            await found[0].update(memory_id, content)

        await _run_mem0_embedder_mutation(update_memory, health_recorder)
        logger.info("Memory updated", memory_id=memory_id)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        """Delete one mem0 memory of a scope the agent reads."""
        if (found := await self._find(ctx, memory_id)) is None:
            raise MemoryNotFoundError(memory_id)
        await found[0].delete(memory_id)
        logger.info("Memory deleted", memory_id=memory_id)

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        """Extract one conversation turn's memories into the agent's scope or the team's."""
        caller = ctx.caller
        metadata: dict[str, object] = {"type": "conversation", "session_id": ctx.session_id}
        # A team or a detached write without a session counts as internal work.
        owner: HelperUsageOwner | None = None
        log_context: dict[str, object]
        if isinstance(caller, str):
            scope = _agent_scope(ctx)
            metadata["agent"] = caller
            log_context = {"agent": caller}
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
            scope = MemoryScope(team_user_id(caller), team_memory_root(ctx.runtime_paths))
            metadata.update(is_team=True, team_members=list(caller))
            log_context = {"team_id": scope.user_id}
        health_recorder = capture_embedder_health_recorder()
        try:
            memory = await self.create_memory(scope.root, ctx.config, runtime_paths=ctx.runtime_paths)
        except AIPolicyError:
            return
        except Exception as exc:
            if (detail := _record_classified_embedder_failure(exc, health_recorder)) is None:
                raise
            logger.warning("Failed to add memory", error=detail, **log_context)
            return
        with counted_mem0_usage() as calls:
            try:
                await _strict_mem0_add(memory, messages, user_id=scope.user_id, metadata=metadata)
            except Exception as error:
                if (detail := _record_classified_embedder_failure(error, health_recorder)) is None:
                    # Unclassified SDK errors may quote the transcript, including in detached writes.
                    logger.error("Failed to add memory", error_type=type(error).__name__, **log_context)  # noqa: TRY400
                else:
                    logger.warning("Failed to add memory", error=detail, **log_context)
                return
            else:
                health_recorder.record(None)
            finally:
                # Extraction tokens are spent even when storing the extracted facts fails afterwards.
                await _record_extraction_usage(ctx.runtime_paths, calls, owner, ctx.requester_id)
        logger.info("Memory added", **log_context)

    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:
        """Return no stable entrypoint context; mem0 has no curated `MEMORY.md`."""
        del ctx
        return MemoryEntrypointContext()

    async def aclose(self) -> None:
        """Each operation releases its own Mem0 store."""
