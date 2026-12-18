"""One bounded selection and lifetime for host-managed automatic recall."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from itertools import chain, zip_longest
from typing import TYPE_CHECKING

from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.config.resolution import memory_backend, memory_recall, memory_reranker
from mindroom.graph_recall_policy import GRAPH_RECALL
from mindroom.knowledge.retrieval import Candidate, o200k_tokens, retrieve
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.messages import stable_serialize, without_scoped_recall
from mindroom.prompt_templates import prompt_template_field_names, render_prompt_template
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.workspaces import runs_in_sandbox_runner

from ._policy import team_user_ids
from .contracts import RecallBatch, RecallContext
from .file_backend import RECALL_DEADLINE_SECONDS, RECALL_SELECTION

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import RunRecord
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

    from .contracts import RecallSource

__all__ = [
    "reauthorize_paused_recall",
    "reauthorize_recall",
    "recall_batches",
    "render_pooled_recall",
    "turn_recall_sources",
]


_BUILTIN_WRITERS = frozenset({"file", "mem0"})


def _configured_scoped_sources(config: Config, agent_name: str) -> tuple[RecallSource, ...]:
    """Compose the built-in scoped readers in the authored order."""
    return tuple(
        source for name in memory_recall(config, agent_name) for source in (GRAPH_RECALL,) if source.name == name
    )


def turn_recall_sources(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[RecallSource, ...]:
    """Only ordinary primary-process agent replies can add scoped recall."""
    if (
        ctx.agent_mode != "standard"
        or ctx.persona is not None
        or ctx.worker_sandbox is not None
        or ctx.tool_names is not None
        or ctx.tool_function_filter is not None
        or ctx.usage_kind is not None
        or runs_in_sandbox_runner(runtime_paths)
    ):
        return ()
    return _configured_scoped_sources(config, ctx.entity_label)


async def recall_batches(query: str, sources: Sequence[RecallSource], ctx: RecallContext) -> list[RecallBatch]:
    """Read only authorized scopes, and discard results if their authorization changed while reading."""
    batches: list[RecallBatch] = []
    if query.strip():
        for source in sources:
            if (scope := source.authorize(ctx)) is None:
                continue
            hits, notice = await source.search(query, ctx, scope)
            batches.append(
                RecallBatch(
                    source.name,
                    [hit for hit in hits if _fits(hit)],
                    scope,
                    notice,
                    check_scope=lambda source=source, scope=scope: source.authorize(ctx) == scope,
                ),
            )
    return batches


def _writer_scope(
    writer: str,
    config: Config,
    agent: str,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> str | None:
    if agent not in config.agents or memory_backend(config, agent) != writer:
        return None
    try:
        storage = resolve_agent_storage(agent, config, paths, identity)
        store = storage.state_root
        if writer == "file":
            store = storage.workspace(config, paths, create=False).file_memory_path
            if store is None:
                return None
        return sha256(stable_serialize([store.as_posix(), sorted(team_user_ids(agent, config))]).encode()).hexdigest()
    except (OSError, ValueError):
        return None


def _authorized_writer_scope(
    writer: str,
    config: Config,
    agent: str,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> str | None:
    scope = _writer_scope(writer, config, agent, paths, identity)
    live = live_runtime_config()
    if live is not None and live is not config and _writer_scope(writer, live, agent, paths, identity) != scope:
        return None
    return scope


def reauthorize_recall(
    messages: list[Message],
    build: AgentBuild,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> list[Message]:
    """Keep a block only if every contributing reader still authorizes its original scope."""
    if not any(message.meta.recall_scopes for message in messages):
        return messages
    ctx = RecallContext(build, config, runtime_paths, identity)
    agent = build.spec.id
    allowed = {
        source.name: scope
        for source in _configured_scoped_sources(config, agent)
        if (scope := source.authorize(ctx)) is not None
    }
    writer = memory_backend(config, agent)
    if (
        writer in _BUILTIN_WRITERS
        and any(
            isinstance(scopes := message.meta.recall_scopes, tuple) and writer in dict(scopes) for message in messages
        )
        and (scope := _authorized_writer_scope(writer, config, agent, runtime_paths, identity)) is not None
    ):
        allowed[writer] = scope
    return list(without_scoped_recall(messages, allowed))


def reauthorize_paused_recall(
    paused: RunRecord,
    build: AgentBuild,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> RunRecord:
    """Project a saved resume before it can dispatch tools or checkpoint ahead of the request hook."""
    messages = reauthorize_recall(paused.messages, build, config, runtime_paths, identity)
    return paused if messages is paused.messages else replace(paused, messages=messages)


def _fits(candidate: Candidate[str]) -> bool:
    budget = RECALL_SELECTION.token_budget
    return bool(candidate.item.strip()) and (budget is None or o200k_tokens(candidate.text) <= budget)


def _ranked(batch: RecallBatch) -> list[tuple[str, str, str]]:
    unique: dict[str, str] = {}
    for hit in batch.hits:
        if _fits(hit):
            unique.setdefault(" ".join(hit.item.casefold().split()), hit.text)
    return [(batch.source, key, text) for key, text in unique.items()]


async def render_pooled_recall(
    query: str,
    batches: Sequence[RecallBatch],
    label: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    identity: ToolExecutionIdentity | None,
) -> tuple[str, frozenset[str], tuple[tuple[str, str], ...]]:
    """Interleave provider ranks once, deduplicate by fact, and carry each selected fact's provenance."""
    by_source = {batch.source: batch for batch in batches if batch.still_allowed()}
    ordered = [by_source.pop(name) for name in memory_recall(config, agent_name) if name in by_source]
    ordered.extend(by_source.values())
    scopes = {batch.source: batch.scope for batch in ordered if batch.scope is not None}
    ranked: dict[str, Candidate[frozenset[str]]] = {}
    # First slot wins the rank. The first scoped rendering wins over an unscoped duplicate.
    for entry in chain.from_iterable(zip_longest(*map(_ranked, ordered))):
        if entry is None:
            continue
        source, key, text = entry
        existing = ranked.get(key)
        if existing is None:
            ranked[key] = Candidate(frozenset({source}), text, 0.0)
        else:
            ranked[key] = Candidate(
                existing.item | {source},
                text if source in scopes and existing.item.isdisjoint(scopes) else existing.text,
                0.0,
            )
    settings = memory_reranker(config, agent_name)
    with agent_ai_policy_scope(config, agent_name):
        selected = await retrieve(
            query,
            list(ranked.values()),
            replace(RECALL_SELECTION, hybrid_score_gap=None, min_rerank_score=settings.threshold if settings else None),
            reranker=configured_reranker(config, runtime_paths) if settings else None,
            deadline_seconds=RECALL_DEADLINE_SECONDS,
        )
    if not selected:
        return "", frozenset(), ()
    exposed = frozenset().union(*(hit.item for hit in selected))
    if any(not batch.still_allowed() for batch in ordered if batch.source in exposed):
        return "", frozenset(), ()
    lines = "\n".join(f"- {hit.text}" for hit in selected)
    template = config.get_prompt("MEMORY_CONTEXT_PROMPT_TEMPLATE")
    rendered = render_prompt_template(
        template,
        context_type="scoped" if not exposed.isdisjoint(scopes) else label,
        memory_lines=lines,
    )
    if "memory_lines" not in prompt_template_field_names(template):
        return rendered, frozenset(), ()
    selected_scopes = tuple((source, scope) for source, scope in scopes.items() if source in exposed)
    writer = memory_backend(config, agent_name)
    # A mixed block is inseparable: bind selected writer hits to the whole read set, including teams.
    if selected_scopes and writer in exposed and writer in _BUILTIN_WRITERS:
        scope = _authorized_writer_scope(writer, config, agent_name, runtime_paths, identity)
        if scope is None:
            return "", frozenset(), ()
        selected_scopes += ((writer, scope),)
    return rendered, exposed, selected_scopes
