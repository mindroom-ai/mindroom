"""Public memory API and orchestration."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.ai_policy import (
    AIPolicyError,
    agent_ai_policy_scope,
    entity_ai_policy_scope,
    is_vector_extraction_allowed,
    require_memory_llm_allowed,
    require_vector_embedder_allowed,
    with_agent_ai_policy_scope,
    with_ai_policy_scope,
)
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.logging_config import get_logger
from mindroom.prompt_rendering.preload import cap_preload_text
from mindroom.prompt_rendering.templates import render_prompt_template
from mindroom.timing import timed
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import current_execution_identity, current_plugins

from ._backend import memory_provider_behavior, resolve_memory_backend
from ._policy import caller_memory_backend
from .contracts import (
    MemoryAddResult,
    MemoryBackendUnavailableError,
    MemoryCallContext,
    MemoryCapabilities,
    MemoryPolicyError,
)
from .entrypoint_snapshots import stable_entrypoint_preamble
from .file_backend import append_agent_daily_file_memory
from .prompting import build_memory_messages, format_memories_as_context
from .shared import MemoryNotFoundError, MemorySearchOutcome

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.memory import MemoryBackend
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookRoomStateEventsQuerier, HookRoomStateSnapshotQuerier
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

    from ._backend import PromptMemoryOverlap, ResolvedMemoryProvider
    from .contracts import MemoryExposure, MemoryOperation
    from .entrypoint_snapshots import ConversationRef
    from .runtime import MemoryRuntime
    from .shared import MemoryEntrypointContext, MemoryResult

__all__ = [
    "MemoryPromptParts",
    "MemorySource",
    "add_agent_memory",
    "allows_completed_conversation_write",
    "append_agent_daily_memory",
    "build_memory_prompt_parts",
    "completed_conversation_destination",
    "conversation_entrypoint_preamble",
    "delete_agent_memory",
    "get_agent_memory",
    "list_all_agent_memories",
    "memory_capabilities",
    "prepare_tool_memory_add",
    "prompt_memory_overlap",
    "search_agent_memories",
    "store_conversation_memory",
    "update_agent_memory",
    "uses_core_embedder_degradation",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class MemoryPromptParts:
    """Stable and turn-local prompt fragments used by the AI layer."""

    session_preamble: str = ""
    transient_turn_context: str = ""


@dataclass(frozen=True)
class MemorySource:
    """Pinned serving view, live state readers and reply snapshot captured for a deferred write."""

    plugins: ConfigPlugins
    room_state_events_querier: HookRoomStateEventsQuerier | None
    room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = None
    turn_id: str | None = None
    exposures: tuple[MemoryExposure, ...] | None = None


def prompt_memory_overlap(config: Config, agent_name: str) -> tuple[MemoryBackend, PromptMemoryOverlap]:
    """Describe recall scheduling without opening the provider or inspecting the workspace."""
    selector = caller_memory_backend(config, agent_name)
    return selector, memory_provider_behavior(selector).prompt_overlap


def completed_conversation_destination(
    config: Config,
    caller: str | Sequence[str],
    *,
    team_name: str | None = None,
) -> MemoryBackend | None:
    """Select the completed-turn destination, leaving solo File memory to auto-flush."""
    selector = caller_memory_backend(config, caller, team_name=team_name)
    behavior = memory_provider_behavior(selector)
    if selector == "none" or (isinstance(caller, str) and behavior.defers_solo_completed_conversation):
        return None
    return selector


def allows_completed_conversation_write(selector: MemoryBackend, pinned_config: Config, live_config: Config) -> bool:
    """Recheck host extraction policy without changing the turn's pinned destination or config."""
    if memory_provider_behavior(selector).enforces_vector_policy:
        return is_vector_extraction_allowed(pinned_config, live_config)
    return True


def prepare_tool_memory_add(config: Config, agent_name: str) -> bool:
    """Enforce host pre-add policy and report whether to run a host similarity search."""
    behavior = memory_provider_behavior(caller_memory_backend(config, agent_name))
    if behavior.enforces_vector_policy:
        # A rejected add must not send its content in the similar-memory lookup either.
        require_vector_embedder_allowed(config, None)
        require_memory_llm_allowed(config)
    return behavior.uses_host_similar_lookup


def uses_core_embedder_degradation(config: Config, agent_name: str) -> bool:
    """Return whether search degradation warrants core embedder guidance."""
    return memory_provider_behavior(caller_memory_backend(config, agent_name)).uses_core_embedder_degradation


def _dispatch_plugins(plugins: ConfigPlugins, config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Only a retired primary may hand the original selector to its live successor."""
    owner = plugins.generation.memory
    if owner is None or not owner.retired or not plugins.generation.primary_owned:
        return plugins
    current = config_plugins(config, runtime_paths)
    successor = current.generation.memory
    if (
        not current.generation.primary_owned
        or successor is None
        or successor.retired
        or successor.stopping
        or not (plugins.runtime_paths == owner.runtime_paths == runtime_paths == successor.runtime_paths)
    ):
        raise MemoryBackendUnavailableError
    return replace(current, plugin_entries=successor.plugin_entries)


def _resolve(
    caller: str | Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    plugins: ConfigPlugins | None,
) -> tuple[str, ResolvedMemoryProvider | None, MemoryRuntime | None]:
    selector = caller_memory_backend(config, caller)
    view = None
    if selector.startswith("plugin:"):
        view = _dispatch_plugins(plugins or current_plugins(config, runtime_paths), config, runtime_paths)
    backend = resolve_memory_backend(selector, runtime_paths, plugins=view)
    return selector, backend, view.generation.memory if view is not None else None


@contextmanager
def _provider_errors(selector: str, *, operation: str) -> Iterator[None]:
    """Never expose an unexpected provider exception to a model or failure log."""
    try:
        yield
    except (MemoryPolicyError, MemoryBackendUnavailableError, MemoryNotFoundError, AIPolicyError):
        raise
    except Exception as exc:
        if not selector.startswith("plugin:"):
            raise
        logger.warning(
            "Memory provider call failed unexpectedly",
            selector=selector,
            operation=operation,
            error_type=type(exc).__name__,
        )
        raise MemoryBackendUnavailableError from None


def memory_capabilities(
    caller: str | Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    plugins: ConfigPlugins | None = None,
) -> MemoryCapabilities:
    """Read the serving provider's promises synchronously, without opening storage."""
    selector, backend, _ = _resolve(caller, config, runtime_paths, plugins)
    with _provider_errors(selector, operation="capabilities"):
        return backend.capabilities if backend is not None else MemoryCapabilities()


def _build_call_context(
    selector: str,
    operation: MemoryOperation,
    caller: str | Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    session_id: str | None,
    user_id: str | None,
    team_name: str | None,
    scope: str | None,
    source: MemorySource | None,
) -> MemoryCallContext:
    if source is not None:
        reader = source.room_state_events_querier
        snapshot_reader = source.room_state_snapshot_querier
        turn_id = source.turn_id
        exposures_sink = None
        frozen_exposures = source.exposures
    else:
        execution_identity = execution_identity or current_execution_identity()
        turn = get_tool_runtime_context()
        exposures_sink = turn._memory_exposures if turn is not None else None
        frozen_exposures = None
        turn_id = (turn._memory_exposure_turn_id or turn.turn_id) if turn is not None else None
        runtime = turn or get_detached_requester_context()
        hooks = runtime.hooks if runtime is not None else None
        reader = hooks.room_state_events_querier if hooks is not None else None
        snapshot_reader = hooks.room_state_snapshot_querier if hooks is not None else None
        if execution_identity is None and user_id is None and runtime is not None:
            user_id = runtime.requester_id
    if execution_identity is not None:
        if session_id is None:
            session_id = execution_identity.session_id
        if user_id is None:
            user_id = execution_identity.requester_id
    return MemoryCallContext(
        backend=selector,
        caller=caller if isinstance(caller, str) else tuple(sorted(caller)),
        config=config,
        runtime_paths=runtime_paths,
        identity=execution_identity,
        operation=operation,
        session_id=session_id,
        requester_id=user_id,
        team_name=None if isinstance(caller, str) else team_name,
        scope=scope,
        room_state_events_querier=reader,
        room_state_snapshot_querier=snapshot_reader,
        turn_id=turn_id,
        _exposures=exposures_sink,
        _frozen_exposures=frozen_exposures,
    )


@asynccontextmanager
async def _memory_call(
    operation: MemoryOperation,
    caller: str | Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    team_name: str | None = None,
    scope: str | None = None,
    source: MemorySource | None = None,
) -> AsyncIterator[tuple[ResolvedMemoryProvider, MemoryCallContext] | None]:
    """Borrow before suspension; keep only provider calls inside the failure boundary."""
    selector, backend, owner = _resolve(caller, config, runtime_paths, source.plugins if source is not None else None)
    borrow = owner.borrow(selector.removeprefix("plugin:")) if owner is not None else nullcontext()
    async with borrow:
        if scope is not None:
            with _provider_errors(selector, operation=operation):
                supported = backend is not None and backend.capabilities.supports_scope_hint
            if not supported:
                msg = "This memory backend does not support scope."
                raise ValueError(msg)
        if backend is None:
            yield None
            return
        ctx = _build_call_context(
            selector,
            operation,
            caller,
            config,
            runtime_paths,
            execution_identity,
            session_id=session_id,
            user_id=user_id,
            team_name=team_name,
            scope=scope,
            source=source,
        )
        with _provider_errors(selector, operation=operation):
            yield backend, ctx


@with_agent_ai_policy_scope
async def add_agent_memory(
    content: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    metadata: dict | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
    *,
    source: MemorySource | None = None,
    scope: str | None = None,
) -> MemoryAddResult | None:
    """Add a memory for an agent."""
    async with _memory_call(
        "add",
        agent_name,
        config,
        runtime_paths,
        execution_identity,
        source=source,
        scope=scope,
    ) as call:
        if call is None:
            return None
        backend, ctx = call
        result = await backend.add(ctx, content, metadata=metadata)
        if ctx.backend.startswith("plugin:") and (
            not isinstance(result, MemoryAddResult)
            or result.status not in {"created", "updated", "duplicate", "similar"}
            or not isinstance(result.similar, tuple)
            or not all(isinstance(row, dict) for row in result.similar)
        ):
            raise TypeError
        return result


@with_agent_ai_policy_scope
def append_agent_daily_memory(
    content: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> MemoryResult:
    """Append one memory entry to today's per-agent daily memory file."""
    return append_agent_daily_file_memory(
        content,
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
    )


@timed("system_prompt_assembly.memory_search")
async def _search(
    backend: ResolvedMemoryProvider,
    ctx: MemoryCallContext,
    query: str,
    *,
    limit: int = 3,
    editable: bool = False,
    recall: bool = False,
) -> MemorySearchOutcome:
    assert ctx.agent_name is not None
    with agent_ai_policy_scope(ctx.config, ctx.agent_name):
        return await backend.search(ctx, query, limit=limit, editable=editable, recall=recall)


async def search_agent_memories(
    query: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    limit: int = 3,
    execution_identity: ToolExecutionIdentity | None = None,
    editable: bool = False,
    recall: bool = False,
    *,
    scope: str | None = None,
) -> MemorySearchOutcome:
    """Search agent memories including team memories; ``editable`` returns only IDs update and delete accept.

    ``recall`` marks the per-turn recall, which semantic file memory narrows by score gap and token budget.
    """
    async with _memory_call("search", agent_name, config, runtime_paths, execution_identity, scope=scope) as call:
        if call is None:
            return MemorySearchOutcome(results=[])
        return await _search(*call, query, limit=limit, editable=editable, recall=recall)


@with_agent_ai_policy_scope
async def list_all_agent_memories(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    limit: int = 100,
    execution_identity: ToolExecutionIdentity | None = None,
    *,
    scope: str | None = None,
) -> list[MemoryResult]:
    """List all memories for an agent."""
    async with _memory_call("list_all", agent_name, config, runtime_paths, execution_identity, scope=scope) as call:
        if call is None:
            return []
        backend, ctx = call
        return await backend.list_all(ctx, limit=limit)


@with_agent_ai_policy_scope
async def get_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> MemoryResult | None:
    """Get a single memory of a scope the agent reads by ID."""
    async with _memory_call("get", agent_name, config, runtime_paths, execution_identity) as call:
        if call is None:
            return None
        backend, ctx = call
        return await backend.get(ctx, memory_id)


@with_agent_ai_policy_scope
async def update_agent_memory(
    memory_id: str,
    content: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> None:
    """Update a single memory of a scope the agent reads by ID."""
    async with _memory_call("update", agent_name, config, runtime_paths, execution_identity) as call:
        if call is not None:
            backend, ctx = call
            await backend.update(ctx, memory_id, content)


@with_agent_ai_policy_scope
async def delete_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> None:
    """Delete a single memory of a scope the agent reads by ID."""
    async with _memory_call("delete", agent_name, config, runtime_paths, execution_identity) as call:
        if call is not None:
            backend, ctx = call
            await backend.delete(ctx, memory_id)


def _render_entrypoint_body(source_path: Path | None, text: str, config: Config, *, kept_copy: bool) -> str:
    """Frame the preloaded memory entrypoint ``text`` as already-inlined context, without its cut marker.

    A ``kept_copy`` body, one a conversation may keep while entries are added, says newer entries may be missing.
    """
    header = render_prompt_template(
        config.get_prompt("FILE_MEMORY_ENTRYPOINT_HEADER_TEMPLATE"),
        memory_path=source_path,
    )
    kept_copy_notice = config.get_prompt("FILE_MEMORY_ENTRYPOINT_KEPT_COPY_NOTICE") if kept_copy else ""
    return "\n".join(part for part in (header, kept_copy_notice, text) if part)


async def _entrypoint_preamble(
    entrypoint: MemoryEntrypointContext,
    ctx: MemoryCallContext,
    conversation: ConversationRef | None,
) -> str:
    """Render the agent's `MEMORY.md` preamble, cut like every preloaded file, or the copy ``conversation`` keeps."""
    if entrypoint.text and entrypoint.source_path is None:
        raise MemoryBackendUnavailableError
    config = ctx.config
    max_chars = config.defaults.max_preload_file_chars
    kept, cut = cap_preload_text(entrypoint.text, max_chars)
    text = kept.strip()
    body = (
        _render_entrypoint_body(entrypoint.source_path, text, config, kept_copy=conversation is not None)
        if text or cut
        else ""
    )
    marker_template = config.get_prompt("PRELOAD_FILE_CUT_MARKER_TEMPLATE")
    preamble = body
    if body and cut:
        preamble += "\n" + render_prompt_template(marker_template, path=entrypoint.source_path, max_chars=max_chars)
    if conversation is None or entrypoint.source_path is None:
        return preamble
    return await run_blocking_until_complete(
        partial(
            stable_entrypoint_preamble,
            conversation,
            entrypoint.source_path,
            body,
            preamble,
            # The marker follows the body, so its template, the limit, and whether it is shown frame the copy too.
            frame=[
                *([ctx.backend] if ctx.backend.startswith("plugin:") else []),
                *(
                    config.get_prompt(f"FILE_MEMORY_ENTRYPOINT_{key}")
                    for key in ("HEADER_TEMPLATE", "KEPT_COPY_NOTICE")
                ),
                marker_template,
                str(max_chars),
                str(cut),
            ],
            lines=None if cut else tuple(entrypoint.text.split("\n")),
            now=time.time(),
        ),
    )


async def conversation_entrypoint_preamble(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    *,
    conversation: ConversationRef,
) -> str:
    """Return the `MEMORY.md` preamble for ``conversation``, loading the file again when its history was compacted."""
    async with _memory_call("load_entrypoint_context", agent_name, config, runtime_paths, execution_identity) as call:
        if call is None:
            return ""
        backend, ctx = call
        if not backend.capabilities.supports_entrypoint_context:
            return ""
        entrypoint = await backend.load_entrypoint_context(ctx)
    return await _entrypoint_preamble(entrypoint, ctx, conversation)


@timed("system_prompt_assembly.memory_enhancement")
async def build_memory_prompt_parts(
    prompt: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
    *,
    conversation: ConversationRef | None = None,
    recall: bool = True,
) -> MemoryPromptParts:
    """Split stable entrypoint context from turn-local searched memories (omitted when ``recall`` is false).

    A turn in ``conversation`` keeps the entrypoint that conversation last sent while its inlined copy only gains lines,
    anywhere in a file within its preload limit, and its prompt cache may be warm.
    """
    logger.debug("Building enhanced prompt", agent=agent_name)
    async with _memory_call("search", agent_name, config, runtime_paths, execution_identity) as call:
        if call is None:
            return MemoryPromptParts()
        backend, ctx = call
        search_outcome = await _search(backend, ctx, prompt, recall=True) if recall else MemorySearchOutcome(results=[])
        label = backend.context_label
        entrypoint = (
            await backend.load_entrypoint_context(replace(ctx, operation="load_entrypoint_context"))
            if backend.capabilities.supports_entrypoint_context
            else None
        )
    agent_memories = search_outcome.results
    if agent_memories:
        logger.debug("Agent memories added", count=len(agent_memories))

    session_preamble = await _entrypoint_preamble(entrypoint, ctx, conversation) if entrypoint is not None else ""

    # The automatic per-turn path must not silently drop the degradation
    # signal: a broken embedder would otherwise look like an agent with no
    # relevant memories, the original ISSUE-237 failure shape.
    degradation_notice = ""
    if (reason := search_outcome.degraded_reason) is not None:
        degradation_notice = reason
        if memory_provider_behavior(ctx.backend).uses_core_embedder_degradation:
            degradation_notice = (
                f"Semantic memory search is unavailable this turn ({reason}); "
                "stored memories may be missing or keyword-only. Do not claim to have checked stored memories."
            )

    memory_context = format_memories_as_context(
        agent_memories,
        label,
        prompt_template=config.get_prompt("MEMORY_CONTEXT_PROMPT_TEMPLATE"),
    )
    transient_turn_context = "\n\n".join(part for part in (degradation_notice, memory_context) if part)
    return MemoryPromptParts(
        session_preamble=session_preamble,
        transient_turn_context=transient_turn_context,
    )


@with_ai_policy_scope(lambda *, config, caller, **_: entity_ai_policy_scope(config, caller))
async def store_conversation_memory(
    prompt: str,
    caller: str | Sequence[str],
    session_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    thread_history: Sequence[ResolvedVisibleMessage] | None = None,
    user_id: str | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
    *,
    team_name: str | None = None,
    source: MemorySource | None = None,
    handoff_author_id: str | None = None,
) -> None:
    """Store one conversation turn of an agent, or of the team the members in ``caller`` form, for future recall."""
    if not prompt:
        return
    async with _memory_call(
        "store_conversation",
        caller,
        config,
        runtime_paths,
        execution_identity,
        session_id=session_id,
        user_id=user_id,
        team_name=team_name,
        source=source,
    ) as call:
        if call is not None:
            backend, ctx = call
            if backend.capabilities.stores_conversations:
                await backend.store_conversation(
                    ctx,
                    build_memory_messages(
                        prompt,
                        thread_history,
                        user_id,
                        include_speakers=ctx.backend == "vector",
                        handoff_author_id=handoff_author_id,
                    ),
                )
