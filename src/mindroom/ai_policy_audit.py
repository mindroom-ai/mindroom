"""Inventory authored AI destinations without resolving credentials or building clients."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import combinations, product
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import urlparse

from mindroom.ai_policy import (
    allowed_tags,
    check_tags_allowed,
    entity_ai_policy_scope,
    intersect_allowlists,
)
from mindroom.config import judgment_resolution as judgments
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AI_PURPOSES
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.knowledge import KnowledgeRerankerConfig
from mindroom.config.resolution import (
    memory_backend,
    memory_reranker,
    memory_search,
    recalls_knowledge_graph,
    team_uses_mem0,
)
from mindroom.embeddings.embedder_health import semantic_embedder_configured
from mindroom.history.policy import static_compaction_fallbacks
from mindroom.matrix_identifiers import authored_rooms_match
from mindroom.providers.key_checks import authored_gemini_upload_endpoint, authored_model_endpoint
from mindroom.reactive_triggers.store import active_triage_judgments
from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, is_ai_service_tool
from mindroom.tool_system.registry import builtin_tool_registry

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from pathlib import Path
    from typing import Any

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.config.judgment import JudgmentConfig
    from mindroom.config.main import Config
    from mindroom.config.models import CompactionConfig
    from mindroom.config.participation import ParticipationConfig
    from mindroom.config.voice import SpeechServiceConfig
    from mindroom.tool_system.declarations import ToolMetadata

__all__ = ["AIPolicyAuditReport", "audit_ai_policy", "has_ai_policy"]


class _Target(NamedTuple):
    destination: str
    provider: str
    tags: Sequence[str]
    endpoint: str | None


class _Site(NamedTuple):
    name: str
    purpose: AIPurpose
    target: str | _Target | None
    fallbacks: tuple[str, ...] | None = None
    fallback_of: str | None = None
    owner: str | tuple[str, ...] | None = None


class _Warning(NamedTuple):
    message: str


type AIPolicyAuditReport = dict[str, Any]  # JSON, shared directly by the CLI and startup warnings.


def _host(value: object) -> str:
    if not isinstance(value, str) or not value:
        return "<provider default>"
    try:
        endpoint = urlparse(value)
        host, port = endpoint.hostname, endpoint.port
    except ValueError:
        return "<invalid endpoint>"
    if not host or endpoint.scheme not in {"http", "https", "ws", "wss"} or any(c.isspace() for c in host):
        return "<invalid endpoint>"
    authority = f"[{host}]" if ":" in host else host
    return f"{endpoint.scheme}://{authority}" + (f":{port}" if port is not None else "")


def _rows(config: Config, use: _Site) -> Iterator[dict[str, Any] | _Warning]:
    target = use.target
    if target is None or (isinstance(target, str) and target not in config.models):
        return

    refs = [target]
    strict = False
    if isinstance(target, str):
        if use.fallbacks is not None:
            refs.extend(use.fallbacks)
        else:
            paid = config.paid_overflow_references(target) if use.purpose == "chat" else []
            refs.extend(paid or config.fallback_references(target))
            strict = bool(paid)
    unreachable = False
    site = use.name
    for i, ref in enumerate(refs):
        if isinstance(ref, str):
            model = config.models[ref]
            dest, provider, tags = f"models.{ref}", model.provider, model.tags
            host = _host(authored_model_endpoint(model))
            if (upload := authored_gemini_upload_endpoint(model)) is not None and (client := _host(upload[1])) != host:
                mode = "Gemini Developer API" if upload[0] is False else "when using the Gemini Developer API,"
                yield _Warning(f"{site}: {dest} sends generation requests to {host}; {mode} file uploads use {client}.")
        else:
            dest, provider, tags, endpoint = ref
            host = _host(endpoint)
        error = check_tags_allowed(config.ai_policy, purpose=use.purpose, destination=dest, tags=tags)
        if unreachable:
            verdict = "UNREACHED"
        elif error is None:
            verdict = "ALLOW"
        else:
            verdict = "EXCLUDED" if i or use.fallback_of else "BLOCK"
            unreachable = not i or strict
        yield {
            "site": site,
            "purpose": use.purpose,
            "destination": dest,
            "provider": provider,
            "host": host,
            "tags": tags,
            "verdict": verdict,
            "hint": error.hint if error else None,
            "fallback_of": use.fallback_of or (site if i else None),
        }


def _judgment(site: str, judge: JudgmentConfig | None, *, owner: str | None = None) -> _Site:
    if judge is None:
        return _Site(site, "judgment", None, owner=owner)
    target = (
        judge.model
        if isinstance(judge, LLMJudgmentConfig)
        else _Target(judge.provider, judge.provider, judge.tags, None)
    )
    return _Site(site, "judgment", target, owner=owner)


def _compaction(
    config: Config,
    site: str,
    settings: CompactionConfig,
    model: str,
    *,
    owner: str | None = None,
) -> _Site:
    # Manual compaction still uses these destinations when automatic compaction is disabled.
    primary = settings.model
    fallbacks = static_compaction_fallbacks(config, settings, primary, model) if primary is not None else ()
    return _Site(f"{site}.compaction.model", "chat", primary, fallbacks=fallbacks, owner=owner)


def _agent_site(name: str) -> str:
    return name if name.startswith("personal_agents.") else f"agents.{name}"


def _has_zone(config: Config, owner: str) -> bool:
    if owner in config.teams:
        members = (
            config.agents[member].allow_ai_tags for member in config.teams[owner].agents if member in config.agents
        )
        return intersect_allowlists(*members) is not None
    return (agent := config.agents.get(owner)) is not None and intersect_allowlists(agent.allow_ai_tags) is not None


def _network_or_code(tool: ToolMetadata) -> bool:
    # Room-bound MindRoom helpers are not external integrations; user code can send anything.
    data = tool.category in {ToolCategory.RESEARCH, ToolCategory.ENTERTAINMENT}
    productivity = tool.category == ToolCategory.PRODUCTIVITY and tool.file_access == ToolFileAccess.NONE
    data |= productivity and bool(tool.dependencies and tool.config_fields)
    connects = tool.setup_type != SetupType.NONE or any(f.type in {"url", "password"} for f in tool.config_fields or ())
    return tool.executes_code or (not tool.requires_room_context and (data or connects))


def _inherited_reply_models(
    config: Config,
    agent: AgentConfig,
    site: _Site,
    *,
    context: str,
    cheap_model: str | None = None,
    include_budget: bool = True,
    primary_suffix: str = "",
) -> Iterator[_Site | _Warning]:
    yield site._replace(name=f"{site.name}{primary_suffix}", target=agent.model)
    if cheap_model is not None:
        yield site._replace(name=f"{site.name}.cheap_model", target=cheap_model)
    if include_budget and config.budgets:
        yield site._replace(name=f"{site.name}.budgets.fallback_model", target=config.budgets.fallback_model)
    unresolved_room_id = False
    for room, ref in config.room_models.items():
        if any(authored_rooms_match(room, own) for own in agent.rooms):
            yield site._replace(name=f"{site.name}.room_models.{room}", target=ref)
        elif any(room.startswith("!") != own.startswith("!") for own in agent.rooms):
            unresolved_room_id = True
    if unresolved_room_id:
        yield _Warning(
            f"{site.name}: offline audit cannot match opaque room IDs to aliases or managed room names between "
            f"room_models and this agent's rooms for inherited {context} destinations.",
        )


def _skill_review_sites(
    config: Config,
    agent: AgentConfig,
    site: str,
    *,
    owner: str,
) -> Iterator[_Site | _Warning]:
    learning = agent.skill_learning
    review = f"{site}.skill_learning"
    if learning.enabled and learning.triage_model is not None:
        yield _Site(f"{review}.triage_model", "memory", learning.triage_model, owner=owner)
    # Manual skill compaction uses the explicit model even when automatic learning is off.
    if learning.model is not None:
        yield _Site(f"{review}.model", "memory", learning.model, owner=owner)
        return
    if not learning.enabled:
        return
    yield from _inherited_reply_models(
        config,
        agent,
        _Site(review, "memory", None, owner=owner),
        context="skill-review",
        include_budget=False,
        primary_suffix=".model",
    )


def _participation_sites(
    config: Config,
    site: str,
    settings: ParticipationConfig | None,
    agent: AgentConfig,
    cheap: str | None,
    *,
    owner: str,
) -> Iterator[_Site | _Warning]:
    if settings is None:
        return
    name = f"{site}.participation"
    if (judge := judgments.participation_judgment(config, settings)) is None:
        reply = _Site(name, "judgment", None, owner=owner)
    else:
        yield _judgment(name, judge, owner=owner)
        reply = _Site(f"{name}.reply_model", "judgment", None, fallback_of=name, owner=owner)
    yield from _inherited_reply_models(config, agent, reply, context="participation", cheap_model=cheap)


def _entity_room_sites(
    config: Config,
    site_prefix: str,
    owner: str,
    rooms: Collection[str],
) -> Iterator[_Site]:
    for room, ref in config.room_models.items():
        if any(authored_rooms_match(room, assigned) for assigned in rooms):
            yield _Site(f"{site_prefix}.room_models.{room}", "chat", ref, owner=owner)
    for room, ref in config.room_thread_summary_models.items():
        if any(authored_rooms_match(room, assigned) for assigned in rooms):
            yield _Site(f"{site_prefix}.room_thread_summary_models.{room}", "summary", ref, owner=owner)

    summary_model = config.room_thread_summary_models.get(owner) or config.defaults.thread_summary_model or "default"
    yield _Site(f"{site_prefix}.thread_summary", "summary", summary_model, owner=owner)
    if config.voice.enabled:
        yield _speech(f"{site_prefix}.voice.stt", config.voice.stt, owner=owner)


def _subagent_model_sites(
    config: Config,
    agent: AgentConfig,
    site: str,
    name: str,
    *,
    workflow: bool,
) -> Iterator[_Site]:
    # A personal template grants self-delegation using its template key, not the synthetic audit name.
    self_target = site.split(".", 2)[1]
    uses_caller_zone = self_target in agent.delegate_to or workflow
    if uses_caller_zone:
        yield _Site(f"{site}.default_subagent_model", "chat", agent.default_subagent_model, owner=name)
    if not agent.allowed_subagent_models:
        return
    caller_zone = intersect_allowlists(agent.allow_ai_tags)
    narrowing = []
    for target in dict.fromkeys(agent.delegate_to):
        if target == self_target or (target_agent := config.agents.get(target)) is None:
            continue
        if intersect_allowlists(caller_zone, target_agent.allow_ai_tags) == caller_zone:
            uses_caller_zone = True
        else:
            narrowing.append(target)
    for model_name in agent.allowed_subagent_models:
        if uses_caller_zone:
            yield _Site(f"{site}.allowed_subagent_models.{model_name}", "chat", model_name, owner=name)
        for target in narrowing:
            yield _Site(
                f"{site}.delegate_to.{target}.allowed_subagent_models.{model_name}",
                "chat",
                model_name,
                owner=(name, target),
            )


def _agent_sites(config: Config) -> Iterator[_Site | _Warning | tuple[str, str]]:
    tools = builtin_tool_registry()
    tool_tags = config.ai_policy.tool_tags if config.ai_policy else {}
    auto_flush = config.memory.auto_flush
    for name, agent in config.agents.items():
        site = _agent_site(name)
        resolved = config.resolve_agent(name)
        cold_cache = judgments.cold_cache(config, name)
        cheap = cold_cache[1] if cold_cache else None
        yield _Site(site, "chat", agent.model, owner=name)
        yield from _subagent_model_sites(config, agent, site, name, workflow="workflow" in resolved.tools.tool_names)
        yield _compaction(config, site, resolved.history_settings.compaction_config, agent.model, owner=name)
        zoned = _has_zone(config, name)
        if zoned:
            yield from _entity_room_sites(config, site, name, agent.rooms)
        yield _Site(f"{site}.listen.model", "chat", agent.listen.model if agent.listen else None, owner=name)
        for automation in resolved.automations:
            yield _Site(f"{site}.automations.{automation.name}.model", "chat", automation.model, owner=name)
        yield from _skill_review_sites(config, agent, site, owner=name)
        if auto_flush.enabled and resolved.memory_backend == "file" and (auto_flush.extractor.model is None or zoned):
            yield _Site(f"{site}.memory.auto_flush", "memory", auto_flush.extractor.model or agent.model, owner=name)
        yield _Site(f"{site}.cheap_model", "chat", cheap, owner=name)
        participation, mid_turn = judgments.participation(config, name), judgments.mid_turn(config, name)
        yield from _participation_sites(config, site, participation, agent, cheap, owner=name)
        for feature, judge in (
            ("mid_turn", judgments.mid_turn_judgment(config, mid_turn) if mid_turn else None),
            ("cold_cache", judgments.cold_cache_judgment(config, *cold_cache) if cold_cache else None),
            ("contacts", judgments.contacts_judgment(config, name)),
        ):
            yield _judgment(f"{site}.{feature}", judge, owner=name)
        tool_overrides = {entry.name: entry.tool_config_overrides for entry in resolved.tools.authored}
        for tool in dict.fromkeys((*resolved.tools.tool_names, *resolved.tools.injected)):
            tool_site = f"{site}.tools.{tool}"
            metadata = tools.get(tool)
            if is_ai_service_tool(tool, metadata):
                opts = tool_overrides.get(tool, {})
                host = next(
                    (
                        opts[key]
                        for key in ("base_url", "host", "api_base", "endpoint", "anthropic_base_url")
                        if opts.get(key)
                    ),
                    None,
                )
                endpoint = host if isinstance(host, str) else None
                yield _Site(
                    tool_site,
                    "ai_tool",
                    _Target(f"tools.{tool}", tool, tool_tags.get(tool, []), endpoint),
                    owner=name,
                )
            elif metadata and _network_or_code(metadata):
                yield tool_site, "tool"


def _team_sites(config: Config) -> Iterator[_Site]:
    for name, team in config.teams.items():
        yield _Site(f"teams.{name}", "chat", team.model, owner=name)
        yield _compaction(
            config,
            f"teams.{name}",
            config.resolve_scope(name).history_settings.compaction_config,
            team.model,
            owner=name,
        )
        if _has_zone(config, name):
            yield from _entity_room_sites(config, f"teams.{name}", name, team.rooms)
            for member in team.agents:
                if (agent := config.agents.get(member)) is not None:
                    yield _Site(f"teams.{name}.agents.{member}", "chat", agent.model, owner=name)


def _room_sites(config: Config) -> Iterator[_Site]:
    entities = (*config.agents.values(), *config.teams.values())
    judge = judgments.router_judgment(config)
    # Keep the most specific reference to each shared room: ID, alias, then managed key.
    shared_rooms = {
        left if left.startswith(("!", "#")) and not right.startswith("!") else right
        for first, second in combinations(entities if judge is None else (), 2)
        for left, right in product(first.rooms, second.rooms)
        if authored_rooms_match(left, right)
    }
    inherited_rooms = shared_rooms.copy()
    for room, ref in config.room_models.items():
        yield _Site(f"room_models.{room}", "chat", ref)
        if entities:
            yield _Site(f"room_models.{room}.routing", "routing", ref)
            matched = {shared for shared in shared_rooms if authored_rooms_match(room, shared)}
            inherited_rooms.difference_update(matched)
            yield _Site(f"room_models.{room}.judgment", "judgment", ref if matched else None)
    for room, ref in config.room_thread_summary_models.items():
        yield _Site(f"room_thread_summary_models.{room}", "summary", ref)
    if entities:
        yield _Site("router.model", "routing", config.router.model)
        inherited_model = config.router.model if inherited_rooms else None
        yield _judgment("router.judgment", judge) if judge else _Site("router.judgment", "judgment", inherited_model)


def _active_sites(
    config: Config,
    triage: dict[str, tuple[str | None, str | None]],
    *,
    ad_hoc_teams: bool,
) -> Iterator[_Site | _Warning | tuple[str, str]]:
    if ad_hoc_teams and (defaults := config.defaults.compaction) is not None:
        yield _compaction(config, "defaults", defaults, "default")
    yield from _agent_sites(config)
    yield from _team_sites(config)
    yield from _room_sites(config)
    for trigger, (alias, target_agent) in triage.items():
        yield _judgment(
            f"reactive_triggers.{trigger}.triage",
            judgments.resolve_judgment(config, alias),
            owner=target_agent,
        )
    if config.defaults.thread_summary_model or config.agents or config.teams:
        yield _Site("defaults.thread_summary_model", "summary", config.defaults.thread_summary_model or "default")
    if config.defaults.composer_edit_model is not None or "default" in config.models:
        model = config.defaults.composer_edit_model or "default"
        fallbacks = tuple(config.fallback_references(model)) if model in config.models else ()
        yield _Site("defaults.composer_edit_model", "chat", model, fallbacks=fallbacks)
    rooms = (config.rooms.get(key) for key in config.managed_room_keys())
    if any(room is None or not room.description.strip() for room in rooms):
        yield _Site("topic_generator", "summary", "default")
    if config.budgets is not None:
        yield _Site("budgets.fallback_model", "chat", config.budgets.fallback_model)
    yield from _memory_sites(config)
    yield from _voice_sites(config)
    yield from ((f"mcp_servers.{name}", "MCP server") for name, mcp in config.mcp_servers.items() if mcp.enabled)
    yield from ((f"plugins[{i}]", "plugin (unresolved)") for i, plugin in enumerate(config.plugins) if plugin.enabled)


def _embedder_target(config: Config) -> _Target:
    embed = config.memory.embedder
    return _Target(embed.config.model, embed.provider, embed.tags, embed.config.host)


def _mem0_llm_target(config: Config) -> _Target:
    if (llm := config.memory.llm) is None:
        return _Target("ollama/default", "ollama", [], None)
    host = llm.config.get(f"{llm.provider}_base_url")
    if not host and (alternate_host := {"ollama": "host", "openrouter": "openai_base_url"}.get(llm.provider)):
        host = llm.config.get(alternate_host)
    model = llm.config.get("model")
    return _Target(
        f"{llm.provider}/{model if isinstance(model, str) else 'default'}",
        llm.provider,
        llm.tags,
        host if isinstance(host, str) else None,
    )


def _scoped_mem0_sites(config: Config, embedder: _Target, mem0_llm: _Target) -> Iterator[_Site]:
    for name in config.agents:
        if memory_backend(config, name) == "mem0" and _has_zone(config, name):
            site = _agent_site(name)
            yield _Site(f"{site}.memory.embedder", "embedding", embedder, owner=name)
            yield _Site(f"{site}.memory.llm", "memory", mem0_llm, owner=name)
    for name in config.teams:
        if team_uses_mem0(config, name) and _has_zone(config, name):
            yield _Site(f"teams.{name}.memory.embedder", "embedding", embedder, owner=name)
            yield _Site(f"teams.{name}.memory.llm", "memory", mem0_llm, owner=name)


def _memory_sites(config: Config) -> Iterator[_Site]:
    memory = config.memory
    embedder = _embedder_target(config)
    mem0_llm = _mem0_llm_target(config)
    backends = {memory_backend(config, name) for name in config.agents}
    if memory.auto_flush.enabled and "file" in backends:
        yield _Site("memory.auto_flush.extractor.model", "memory", memory.auto_flush.extractor.model)
    uses_mem0 = "mem0" in (backends or {memory_backend(config, None)}) or any(
        team_uses_mem0(config, name) for name in config.teams
    )
    graph = bool(config.knowledge_graph_agents())
    if semantic_embedder_configured(config):
        yield _Site("memory.embedder", "embedding", embedder)
    if uses_mem0:
        yield _Site("memory.llm", "memory", mem0_llm)
    yield from _scoped_mem0_sites(config, embedder, mem0_llm)
    composed = [name for name in config.agents if recalls_knowledge_graph(config, name)]
    for name in composed:
        if _has_zone(config, name) and memory_backend(config, name) != "mem0":
            yield _Site(f"{_agent_site(name)}.memory.embedder", "embedding", embedder, owner=name)
    yield _Site("knowledge_graph.model", "memory", config.knowledge_graph.model if graph else None)
    for name, base in config.knowledge_bases.items():
        if base.mode == "semantic":
            yield _Site(f"knowledge_bases.{name}.chunk_context_model", "memory", base.chunk_context_model)
    composed_rerank = [name for name in composed if memory_reranker(config, name) is not None]
    if (rerank := config.reranker) and (
        composed_rerank
        # Explicit knowledge search can rerank the semantic file overlay independently of pooled recall.
        or any(
            memory_backend(config, name) == "file" and memory_search(config, name).mode == "semantic"
            for name in config.agents
        )
        or any(base.mode == "semantic" for base in config.knowledge_bases.values())
        or any(policy.private_agent_knowledge_enabled for policy in config.get_agent_policies().values())
    ):
        model = rerank.model if isinstance(rerank, KnowledgeRerankerConfig) else rerank.provider
        host = rerank.url if rerank.provider == "cohere" else None
        target = _Target(model, rerank.provider, rerank.tags, host)
        yield _Site("reranker", "rerank", target)
        yield from (
            _Site(f"{_agent_site(name)}.reranker", "rerank", target, owner=name)
            for name in composed_rerank
            if _has_zone(config, name)
        )


def _speech(site: str, service: SpeechServiceConfig, *, owner: str | None = None) -> _Site:
    return _Site(site, "speech", _Target(service.model, service.provider, service.tags, service.host), owner=owner)


def _voice_sites(config: Config) -> Iterator[_Site]:
    voice, calls = config.voice, config.calls
    if voice.enabled or voice.dictation_enabled or calls.transcripts.enabled:
        yield _speech("voice.stt", voice.stt)
    if voice.enabled:
        yield _Site("voice.intelligence.model", "speech", voice.intelligence.model)
    if calls.transcripts.enabled:
        yield _Site("calls.transcripts.notes_model", "summary", calls.transcripts.notes_model)
    if not calls.enabled:
        return
    authored = config.authored_model_dump().get("calls", {}) if config.personal_agents else {}
    assignments = calls.agents | authored.get("agents", {})
    for name in dict.fromkeys(assignments.values()):
        profile, site = calls.profiles[name], f"calls.profiles.{name}"
        if profile.backend == "cascaded":
            yield _speech(f"{site}.stt", profile.stt)
            yield _speech(f"{site}.tts", profile.tts)
        else:
            yield _Site(site, "speech", _Target(profile.model, "openai", profile.tags, None))
    for agent, name in assignments.items():
        profile = calls.profiles[name]
        if profile.backend == "realtime":
            continue
        field, ref = ("model", profile.model) if profile.backend == "cascaded" else ("agent_model", profile.agent_model)
        owners = (
            (f"personal_agents.{agent}.agent", *(f"personal_agents.{agent}.users[{user}]" for user in template.users))
            if (template := config.personal_agents.get(agent)) is not None
            else (agent if agent in config.agents else None,)
        )
        site = f"calls.profiles.{name}.{field}"
        for owner in owners:
            yield _Site(f"{_agent_site(owner)}.{site}" if owner is not None else site, "chat", ref, owner=owner)


def _configured_tags(config: Config) -> set[str]:
    tags = {tag for model in config.models.values() for tag in model.tags}
    for judge in config.judgments.values():
        if not isinstance(judge, LLMJudgmentConfig):
            tags.update(judge.tags)
    for destination in (config.memory.embedder, config.memory.llm, config.reranker, config.voice.stt):
        if destination is not None:
            tags.update(destination.tags)
    for profile in config.calls.profiles.values():
        if profile.backend == "cascaded":
            tags.update(profile.stt.tags, profile.tts.tags)
        else:
            tags.update(profile.tags)
    if config.ai_policy:
        tools = builtin_tool_registry()
        for name, values in config.ai_policy.tool_tags.items():
            known_ai = name == "avatar_generation" or is_ai_service_tool(name, tools.get(name))
            if known_ai or (config.plugins and name not in tools):
                tags.update(values)
    return tags


def _with_templates(config: Config) -> Config:
    if not config.personal_agents:
        return config
    agents = dict(config.agents)
    for name, template in config.personal_agents.items():
        site = f"personal_agents.{name}"
        agents[f"{site}.agent"] = template.agent
        base = template.agent.model_dump(exclude_unset=True)
        for user, overrides in template.users.items():
            agents[f"{site}.users[{user}]"] = AgentConfig.model_validate(base | overrides)
    return config.model_copy(update={"agents": agents})


def _tag_findings(configured: set[str], referenced: set[str], *, active: bool) -> Iterator[tuple[str, str]]:
    if unused := referenced - configured:
        yield "warning", f"ai_policy tags matching no configured destination: {', '.join(sorted(unused))}"
    if active and (unused := configured - referenced):
        yield "warning", f"Destination tags not referenced by ai_policy: {', '.join(sorted(unused))}"


def has_ai_policy(config: Config) -> bool:
    """Return whether this config opts into instance or agent AI policy."""
    agents = (*config.agents.values(), *(template.agent for template in config.personal_agents.values()))
    return config.ai_policy is not None or any(agent.allow_ai_tags not in (None, "any") for agent in agents)


def audit_ai_policy(
    config: Config,
    *,
    control_state_root: Path | None = None,
    blocked_only: bool = False,
) -> AIPolicyAuditReport:
    """Inventory active AI destinations, without provider or plugin initialization."""
    active = has_ai_policy(config)
    # Ad hoc teams need two real agents, not two projections of a personal-agent template.
    ad_hoc_teams = len(config.agents) >= 2
    config = _with_templates(config)
    policy = config.ai_policy
    accepted = {p: "any" if (tags := allowed_tags(policy, p)) is None else sorted(tags) for p in AI_PURPOSES}
    allowlists = (policy.default, *policy.purposes.values()) if policy else ()
    referenced = {tag for tags in allowlists if tags != "any" for tag in tags}
    referenced.update(
        tag for agent in config.agents.values() if isinstance(tags := agent.allow_ai_tags, list) for tag in tags
    )
    configured = _configured_tags(config)
    by_tag = {
        tag: [p for p in accepted if accepted[p] == "any" or tag in accepted[p]]
        for tag in sorted(configured | referenced)
    }
    triage = (
        active_triage_judgments(control_state_root) if control_state_root and config.triggers.is_reactive_active else {}
    )
    entries, egress, findings = [], {}, []
    if triage is None:
        findings.append(("warning", "Could not read reactive trigger state; triage judgments were not audited."))
    findings.extend(_tag_findings(configured, referenced, active=active))
    for use in _active_sites(config, triage or {}, ad_hoc_teams=ad_hoc_teams):
        if isinstance(use, _Warning):
            findings.append(("warning", use.message))
            continue
        if not isinstance(use, _Site):
            site, kind = use
            egress[site] = kind
            continue
        with entity_ai_policy_scope(config, use.owner) if use.owner is not None else nullcontext():
            rows = list(_rows(config, use))
        for row in rows:
            if isinstance(row, _Warning):
                findings.append(("warning", row.message))
                continue
            verdict, dest, hint = row["verdict"], row["destination"], row["hint"] or ""
            if verdict == "BLOCK":
                findings.append(("warning", f"{row['site']}: {dest} is blocked for {use.purpose}. {hint}".rstrip()))
            elif verdict == "EXCLUDED":
                findings.append(("info", f"{row['site']}: fallback {dest} excluded for {use.purpose}. {hint}".rstrip()))
            if not blocked_only or verdict in {"BLOCK", "EXCLUDED"}:
                entries.append(row)
    return {
        "active": active,
        "by_purpose": accepted,
        "by_tag": by_tag,
        "entries": entries,
        "ungoverned_egress": egress,
        "findings": findings,
        "blocked_primary_count": sum(row["verdict"] == "BLOCK" for row in entries),
        "degraded_fallback_count": sum(row["verdict"] == "EXCLUDED" for row in entries),
    }
