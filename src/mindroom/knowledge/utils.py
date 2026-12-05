"""Shared knowledge base utilities used by both bot.py and openai_compat.py."""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING

from mindroom.ai_policy import (
    agent_ai_policy_scope,
    check_tags_allowed,
    is_model_allowed,
    refresh_active_ai_policy_scope,
    restricted_ai_policy_scope,
    retained_destination,
)
from mindroom.config.models import fallback_references
from mindroom.config.resolution import agent_knowledge_base_ids
from mindroom.embeddings.errors import extract_classified_embedder_detail
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.knowledge.refresh_policy import (
    ready_index_effective_availability,
    refresh_cooldown_key,
    refresh_trigger,
)
from mindroom.knowledge.registry import (
    PublishedIndexResolution,
    get_published_index,
    refresh_target_for_published_index_key,
)
from mindroom.knowledge.rerank import build_reranker
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.logging_config import get_logger
from mindroom.runtime_protocols import SupportsConfigOrchestrator  # noqa: TC001
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import live_runtime_config

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.config.knowledge import RerankerConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.rerank import Reranker
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "KnowledgeAccessSupport",
    "KnowledgeAvailabilityDetail",
    "KnowledgeBaseAccessResolution",
    "configured_reranker",
    "file_memory_refresh_allowed",
    "format_knowledge_availability_notice",
    "knowledge_runtime_identity",
    "resolve_agent_knowledge_access",
    "resolve_agent_knowledge_access_async",
    "resolve_knowledge_base_access_async",
    "semantic_agent_knowledge_base_ids",
]

logger = get_logger(__name__)
# Metadata may wait on a writer. Keep those waits out of the default executor,
# which also serves unrelated filesystem and credential work. Threads start
# lazily and remain bounded for the process lifetime, including after cancellation.
_KNOWLEDGE_LOOKUP_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mindroom_knowledge_lookup")


@dataclass(frozen=True)
class KnowledgeAvailabilityDetail:
    """Availability plus whether this turn received a last-good index."""

    availability: KnowledgeAvailability
    search_available: bool
    last_error: str | None = None


@dataclass(frozen=True)
class _KnowledgeResolution:
    """Resolved knowledge plus availability diagnostics for one agent."""

    knowledge: AgentKnowledge | None
    unavailable: Mapping[str, KnowledgeAvailabilityDetail] = field(default_factory=dict)


@dataclass(frozen=True)
class KnowledgeBaseAccessResolution:
    """Resolved access for one configured knowledge base."""

    knowledge: AgentKnowledge | None
    availability: KnowledgeAvailability
    last_error: str | None = None


def _knowledge_source_description(base_id: str, config: Config) -> KnowledgeSourceDescription:
    """Return what the model is told about one queryable knowledge base."""
    base_config = config.get_knowledge_base_config(base_id)
    description = " ".join(base_config.description.split())
    private_agent = config.get_private_knowledge_base_agent(base_id)
    if not description and private_agent is not None:
        description = f"Private knowledge for agent '{private_agent}' scoped to the current requester."
    return KnowledgeSourceDescription(base_id=base_id, description=description)


def _lookup_knowledge_for_base(
    base_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> PublishedIndexResolution | None:
    """Resolve one configured base ID to its current published index."""
    try:
        return get_published_index(
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        )
    except ValueError:
        logger.exception("Published knowledge index lookup failed", base_id=base_id)
        return None


def file_memory_refresh_allowed(agent_name: str, config: Config) -> bool:
    """Return whether an agent's own file-memory overlay may schedule a semantic refresh."""
    with agent_ai_policy_scope(config, agent_name):
        return (
            restricted_ai_policy_scope() is None
            or check_tags_allowed(
                config.ai_policy,
                purpose="embedding",
                destination="memory.embedder",
                tags=config.memory.embedder.tags,
                site="knowledge_refresh",
                consequence="skipped",
            )
            is None
        )


def _agent_refresh_scheduler(
    scheduler: KnowledgeRefreshScheduler | None,
    config: Config,
    agent_name: str,
    base_id: str,
    file_memory_base_id: str | None,
) -> KnowledgeRefreshScheduler | None:
    if scheduler is None or (
        base_id != file_memory_base_id and config.get_private_knowledge_base_agent(base_id) != agent_name
    ):
        return scheduler
    if not file_memory_refresh_allowed(agent_name, config):
        return None
    if model := config.get_knowledge_base_config(base_id).chunk_context_model:
        # The refresh child does not inherit the agent scope, including for model fallbacks.
        with agent_ai_policy_scope(config, agent_name):
            if restricted_ai_policy_scope() is not None and any(
                not is_model_allowed(config.ai_policy, config.models, ref, purpose="memory")
                for ref in (model, *fallback_references(config.models, model))
            ):
                return None
    return scheduler


def _schedule_refresh_for_availability(
    refresh_scheduler: KnowledgeRefreshScheduler,
    base_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    lookup: PublishedIndexResolution,
    availability: KnowledgeAvailability,
    wall_now: datetime,
) -> KnowledgeAvailability:
    """Apply the refresh policy for one resolved base no refresh is running for: throttle, schedule, report."""
    trigger = refresh_trigger(
        lookup=lookup,
        availability=availability,
        config=config,
        wall_now=wall_now,
    )
    if trigger is None:
        return availability
    scheduled = refresh_scheduler.schedule_refresh_after_cooldown(
        base_id,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        cooldown_key=refresh_cooldown_key(lookup, config, runtime_paths, availability),
        cooldown_seconds=trigger.cooldown_seconds,
    )
    return trigger.availability_while_refreshing if scheduled else availability


def semantic_agent_knowledge_base_ids(agent_name: str, config: Config) -> tuple[str, ...]:
    """Return the configured knowledge bases an agent searches semantically."""
    return tuple(
        base_id
        for base_id in agent_knowledge_base_ids(config, agent_name)
        if config.get_knowledge_base_config(base_id).mode == "semantic"
    )


def _resolve_base_knowledge(
    base_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    execution_identity: ToolExecutionIdentity | None,
) -> tuple[KnowledgeSource | None, KnowledgeAvailability, str | None]:
    """Resolve one knowledge base source with its effective availability and last error."""
    lookup = _lookup_knowledge_for_base(
        base_id,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
    )
    return _finish_base_knowledge_resolution(
        base_id,
        lookup=lookup,
        config=config,
        runtime_paths=runtime_paths,
        refresh_scheduler=refresh_scheduler,
        execution_identity=execution_identity,
    )


async def _resolve_base_knowledge_async(
    base_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    execution_identity: ToolExecutionIdentity | None,
) -> tuple[KnowledgeSource | None, KnowledgeAvailability, str | None]:
    """Resolve one knowledge base without blocking the event loop on storage I/O."""
    lookup = await asyncio.get_running_loop().run_in_executor(
        _KNOWLEDGE_LOOKUP_EXECUTOR,
        contextvars.copy_context().run,
        partial(
            _lookup_knowledge_for_base,
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        ),
    )
    return _finish_base_knowledge_resolution(
        base_id,
        lookup=lookup,
        config=config,
        runtime_paths=runtime_paths,
        refresh_scheduler=refresh_scheduler,
        execution_identity=execution_identity,
    )


def _finish_base_knowledge_resolution(
    base_id: str,
    *,
    lookup: PublishedIndexResolution | None,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    execution_identity: ToolExecutionIdentity | None,
) -> tuple[KnowledgeSource | None, KnowledgeAvailability, str | None]:
    """Finish one lookup on the caller's thread, including refresh scheduling."""
    # A cold index has a resolution; None means the binding lookup raised.
    if lookup is None:
        return None, KnowledgeAvailability.REFRESH_FAILED, None
    # One instant per resolve: the poll-interval boundary must not be evaluated
    # against two different clock readings within a single turn.
    wall_now = datetime.now(tz=UTC)
    refreshing = refresh_scheduler is not None and refresh_scheduler.is_refreshing(
        refresh_target_for_published_index_key(lookup.key),
    )
    if refreshing:
        lookup = lookup.while_refreshing()
    availability = ready_index_effective_availability(lookup, config, wall_now=wall_now)
    source = (
        KnowledgeSource(description=_knowledge_source_description(base_id, config), index=lookup.reader)
        if lookup.reader is not None
        else None
    )
    if refresh_scheduler is not None and not refreshing:
        availability = _schedule_refresh_for_availability(
            refresh_scheduler,
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            lookup=lookup,
            availability=availability,
            wall_now=wall_now,
        )
    return source, availability, lookup.status.last_error


def _agent_knowledge_base_ids(
    agent_name: str,
    config: Config,
    file_memory_base_id: str | None,
    only: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Return the bases one agent searches; a narrowed set keeps only the configured bases it names."""
    base_ids = semantic_agent_knowledge_base_ids(agent_name, config)
    if only is not None:
        return tuple(base_id for base_id in base_ids if base_id in only)
    return (*base_ids, file_memory_base_id) if file_memory_base_id is not None else base_ids


def resolve_agent_knowledge_access(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
    only: tuple[str, ...] | None = None,
) -> _KnowledgeResolution:
    """Resolve configured knowledge base(s) with diagnostics for one agent, narrowed to ``only`` when set."""
    # A narrowed resolution never searches file memory, so it skips building that overlay.
    file_memory = (
        None
        if only is not None
        else resolve_agent_file_memory_knowledge(agent_name, config, runtime_paths, execution_identity)
    )
    effective_config = file_memory.config if file_memory is not None else config
    file_memory_base_id = file_memory.base_id if file_memory is not None else None
    base_ids = _agent_knowledge_base_ids(
        agent_name,
        config,
        file_memory_base_id,
        only,
    )
    resolved_bases = [
        _resolve_base_knowledge(
            base_id,
            config=effective_config,
            runtime_paths=runtime_paths,
            refresh_scheduler=_agent_refresh_scheduler(
                refresh_scheduler,
                effective_config,
                agent_name,
                base_id,
                file_memory_base_id,
            ),
            execution_identity=execution_identity,
        )
        for base_id in base_ids
    ]
    return _merge_agent_knowledge_resolutions(
        agent_name,
        base_ids,
        resolved_bases,
        reranker=configured_reranker(config, runtime_paths),
    )


async def resolve_agent_knowledge_access_async(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
    only: tuple[str, ...] | None = None,
) -> _KnowledgeResolution:
    """Resolve agent knowledge without blocking the event loop on published-index I/O, narrowed to ``only`` when set."""
    # A narrowed resolution never searches file memory, so it skips building that overlay.
    file_memory = (
        None
        if only is not None
        else await asyncio.to_thread(
            resolve_agent_file_memory_knowledge,
            agent_name,
            config,
            runtime_paths,
            execution_identity,
        )
    )
    effective_config = file_memory.config if file_memory is not None else config
    file_memory_base_id = file_memory.base_id if file_memory is not None else None
    base_ids = _agent_knowledge_base_ids(
        agent_name,
        config,
        file_memory_base_id,
        only,
    )
    resolved_bases = [
        await _resolve_base_knowledge_async(
            base_id,
            config=effective_config,
            runtime_paths=runtime_paths,
            refresh_scheduler=_agent_refresh_scheduler(
                refresh_scheduler,
                effective_config,
                agent_name,
                base_id,
                file_memory_base_id,
            ),
            execution_identity=execution_identity,
        )
        for base_id in base_ids
    ]
    return _merge_agent_knowledge_resolutions(
        agent_name,
        base_ids,
        resolved_bases,
        reranker=configured_reranker(config, runtime_paths),
    )


@dataclass(frozen=True)
class _DeferredReranker:
    """The configured reranker, built each time it scores.

    A slow build, such as the first install of the sentence-transformers extra, then counts against the caller's
    deadline; a search that finds a build of the same config running waits for it, and a failed build fails that
    scoring, which keeps the search order.
    """

    config: RerankerConfig
    runtime_paths: RuntimePaths
    source_config: Config

    async def ascore(self, query: str, documents: Sequence[str]) -> list[float]:
        active = live_runtime_config() or (
            context.config if (context := get_tool_runtime_context()) else self.source_config
        )
        with refresh_active_ai_policy_scope(active):
            config, policy = self.config, active.ai_policy
            if policy is not None or restricted_ai_policy_scope() is not None:
                config = retained_destination(config, active.reranker)
            reranker = await build_reranker(config, self.runtime_paths, ai_policy=policy)
            return await reranker.ascore(query, documents)


def configured_reranker(config: Config, runtime_paths: RuntimePaths) -> Reranker | None:
    """Return the configured reranker, built when it scores, or None when none is configured."""
    return None if config.reranker is None else _DeferredReranker(config.reranker, runtime_paths, config)


def _merge_agent_knowledge_resolutions(
    agent_name: str,
    base_ids: tuple[str, ...],
    resolved_bases: list[tuple[KnowledgeSource | None, KnowledgeAvailability, str | None]],
    *,
    reranker: Reranker | None,
) -> _KnowledgeResolution:
    """Merge per-base resolution results into one agent knowledge handle."""
    initializing_base_ids: list[str] = []
    missing_base_ids: list[str] = []
    unavailable_bases: dict[str, KnowledgeAvailabilityDetail] = {}
    sources: list[KnowledgeSource] = []
    for base_id, (source, availability, last_error) in zip(base_ids, resolved_bases, strict=True):
        if availability is not KnowledgeAvailability.READY:
            unavailable_bases[base_id] = KnowledgeAvailabilityDetail(
                availability=availability,
                search_available=source is not None,
                last_error=last_error,
            )
        if source is None:
            if availability is KnowledgeAvailability.INITIALIZING:
                initializing_base_ids.append(base_id)
            else:
                missing_base_ids.append(base_id)
            continue
        sources.append(source)

    if initializing_base_ids:
        logger.info(
            "Knowledge bases awaiting first publication for agent",
            agent_name=agent_name,
            knowledge_bases=initializing_base_ids,
        )
    if missing_base_ids:
        logger.warning(
            "Knowledge bases not available for agent",
            agent_name=agent_name,
            knowledge_bases=missing_base_ids,
            availability={base_id: unavailable_bases[base_id].availability.value for base_id in missing_base_ids},
        )
    return _KnowledgeResolution(
        knowledge=AgentKnowledge(sources=tuple(sources), reranker=reranker) if sources else None,
        unavailable=unavailable_bases,
    )


async def resolve_knowledge_base_access_async(
    base_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
) -> KnowledgeBaseAccessResolution:
    """Resolve one knowledge base, without going through an agent assignment or blocking the loop on index I/O."""
    source, availability, last_error = await _resolve_base_knowledge_async(
        base_id,
        config=config,
        runtime_paths=runtime_paths,
        refresh_scheduler=None,
        execution_identity=execution_identity,
    )
    return KnowledgeBaseAccessResolution(
        knowledge=AgentKnowledge(sources=(source,)) if source is not None else None,
        availability=availability,
        last_error=last_error,
    )


def _stale_availability_notice(base_id: str, *, search_available: bool) -> str:
    if search_available:
        return (
            f"Knowledge base `{base_id}` may be stale while a refresh is pending this turn. "
            "Do not claim to have searched the latest contents."
        )
    return (
        f"Knowledge base `{base_id}` is unavailable for semantic search this turn because its stale published index "
        "could not be loaded. Do not claim to have searched it."
    )


def format_knowledge_availability_notice(
    unavailable_bases: Mapping[str, KnowledgeAvailabilityDetail],
) -> str | None:
    """Render one user-facing notice for unavailable or stale knowledge bases."""
    if not unavailable_bases:
        return None

    lines: list[str] = []
    for base_id, detail in sorted(unavailable_bases.items()):
        availability = detail.availability
        search_available = detail.search_available

        if availability is KnowledgeAvailability.INITIALIZING:
            lines.append(
                f"Knowledge base `{base_id}` is initializing and unavailable for semantic search this turn. "
                "Do not claim to have searched it.",
            )
        elif availability is KnowledgeAvailability.CONFIG_MISMATCH:
            if search_available:
                lines.append(
                    f"Knowledge base `{base_id}` is refreshing against newer config and may be stale this turn. "
                    "Do not claim to have searched the latest contents.",
                )
            else:
                lines.append(
                    f"Knowledge base `{base_id}` is unavailable for semantic search this turn because its "
                    "published index does not match current config. Do not claim to have searched it.",
                )
        elif availability is KnowledgeAvailability.STALE:
            lines.append(_stale_availability_notice(base_id, search_available=search_available))
        elif availability is KnowledgeAvailability.REFRESH_FAILED:
            # Persisted last_error is operator-grade free text; only the fixed
            # classified embedder vocabulary may enter model-facing prompts.
            classified_cause = extract_classified_embedder_detail(detail.last_error)
            cause = f" Last error: {classified_cause}" if classified_cause else ""
            if search_available:
                lines.append(
                    f"Knowledge base `{base_id}` had a recent refresh failure and may be stale this turn. "
                    f"Do not claim to have searched the latest contents.{cause}",
                )
            else:
                lines.append(
                    f"Knowledge base `{base_id}` is unavailable for semantic search this turn after a refresh "
                    f"failure. Do not claim to have searched it.{cause}",
                )
    return "\n".join(lines) if lines else None


@dataclass
class KnowledgeAccessSupport:
    """Resolve live knowledge access for one runtime without routing through AgentBot."""

    runtime: SupportsConfigOrchestrator
    runtime_paths: RuntimePaths

    async def resolve_for_agent_async(
        self,
        agent_name: str,
        *,
        execution_identity: ToolExecutionIdentity | None = None,
    ) -> _KnowledgeResolution:
        """Return current knowledge without blocking the event loop on index I/O."""
        return await resolve_agent_knowledge_access_async(
            agent_name,
            self.runtime.config,
            self.runtime_paths,
            refresh_scheduler=self.runtime.orchestrator.knowledge_refresh_scheduler,
            execution_identity=execution_identity,
        )


def knowledge_runtime_identity(knowledge: AgentKnowledge | None) -> tuple[int, ...]:
    """Identify the stable published index handles behind one resolved knowledge view."""
    if knowledge is None:
        return ()
    return tuple(id(source.index) for source in knowledge.sources)
