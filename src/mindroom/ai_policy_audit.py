"""Inventory authored AI destinations without resolving credentials or building clients."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse

from mindroom.ai_policy import allowed_tags, check_tags_allowed
from mindroom.config import judgment_resolution as judgments
from mindroom.config.ai_policy import AI_PURPOSES
from mindroom.config.calls import CascadedCallProfile
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.knowledge import KnowledgeRerankerConfig
from mindroom.config.models import fallback_order, split_model_reference
from mindroom.config.resolution import cheap_model, memory_backend
from mindroom.embeddings.embedder_health import semantic_embedder_configured
from mindroom.tool_system.declarations import SetupType, is_ai_service_tool
from mindroom.tool_system.registry import builtin_tool_registry

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from mindroom.config.ai_policy import AIPurpose, AITagAllowlist
    from mindroom.config.judgment import JudgmentConfig
    from mindroom.config.main import Config
    from mindroom.config.models import CompactionConfig

# Network tools that do not necessarily declare integration setup or execute code.
_NETWORK_TOOLS = frozenset(
    [
        "airflow",
        "arxiv",
        "aws_lambda",
        "baidusearch",
        "browser",
        "browser_mcp",
        "crawl4ai",
        "custom_api",
        "duckduckgo",
        "google_scholar",
        "googlesearch",
        "hackernews",
        "matrix_api",
        "matrix_message",
        "matrix_room",
        "matrix_user",
        "newspaper4k",
        "openbb",
        "pubmed",
        "reddit",
        "searxng",
        "spider",
        "trafilatura",
        "website",
        "wikipedia",
        "yfinance",
        "youtube",
    ],
)
type _Target = tuple[str, str, list[str], object]  # Destination, provider, tags, configured endpoint.


@dataclass(frozen=True)
class AIFallbackAuditEntry:
    """One candidate in a site's fallback order."""

    site: str
    destination: str
    provider: str
    host: str
    tags: list[str]
    verdict: Literal["ALLOW", "BLOCK", "EXCLUDED", "UNREACHED"]
    hint: str | None


@dataclass(frozen=True)
class AIAuditEntry(AIFallbackAuditEntry):
    """A primary AI call site and its possible fallbacks."""

    purpose: AIPurpose
    accepted: AITagAllowlist
    fallbacks: tuple[AIFallbackAuditEntry, ...] = ()


@dataclass(frozen=True)
class UngovernedEgressEntry:
    """An external integration outside the AI allowlist."""

    site: str
    kind: str


@dataclass(frozen=True)
class AIPolicyAuditReport:
    """Offline inventory, including policy diagnostics and general egress."""

    active: bool
    by_purpose: dict[AIPurpose, AITagAllowlist]
    by_tag: dict[str, list[AIPurpose]]
    unused_policy_tags: tuple[str, ...]
    unused_destination_tags: tuple[str, ...]
    entries: tuple[AIAuditEntry, ...]
    ungoverned_egress: tuple[UngovernedEgressEntry, ...]

    @property
    def blocked_primary_count(self) -> int:
        """Count denials of active primary destinations, not fallback candidates."""
        return sum(entry.verdict == "BLOCK" for entry in self.entries)

    @property
    def degraded_fallback_count(self) -> int:
        """Count denied fallback candidates of allowed primaries."""
        return sum(fallback.verdict == "EXCLUDED" for entry in self.entries for fallback in entry.fallbacks)

    def visible_entries(self, *, blocked_only: bool) -> Iterator[AIAuditEntry]:
        """Keep blocked primary rows and excluded fallback rows when filtering."""
        for entry in self.entries:
            excluded = tuple(fallback for fallback in entry.fallbacks if fallback.verdict == "EXCLUDED")
            if not blocked_only or entry.verdict == "BLOCK" or excluded:
                yield replace(entry, fallbacks=excluded) if blocked_only else entry

    def unused_tag_warnings(self) -> Iterator[str]:
        """Describe mismatches between policy allowlists and configured destination tags."""
        if self.unused_policy_tags:
            yield f"ai_policy tags matching no configured destination: {', '.join(self.unused_policy_tags)}"
        if self.unused_destination_tags:
            yield f"Destination tags not referenced by ai_policy: {', '.join(self.unused_destination_tags)}"

    def findings(self) -> Iterator[tuple[Literal["warning", "info"], str]]:
        """Share non-blocking findings between the CLI and the runtime logger."""
        for warning in self.unused_tag_warnings():
            yield "warning", warning
        for entry in self.entries:
            if entry.verdict == "BLOCK":
                hint = f" {entry.hint}" if entry.hint else ""
                yield "warning", f"{entry.site}: {entry.destination} is blocked for {entry.purpose}.{hint}"
            for fallback in entry.fallbacks:
                if fallback.verdict == "EXCLUDED":
                    hint = f" {fallback.hint}" if fallback.hint else ""
                    yield (
                        "info",
                        f"{fallback.site}: fallback {fallback.destination} excluded for {entry.purpose}.{hint}",
                    )

    def to_dict(self, *, blocked_only: bool = False) -> dict[str, Any]:
        """Return the JSON-serializable report. Filtering does not change its totals."""
        return asdict(replace(self, entries=tuple(self.visible_entries(blocked_only=blocked_only)))) | {
            "blocked_primary_count": self.blocked_primary_count,
            "degraded_fallback_count": self.degraded_fallback_count,
        }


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


class _Inventory:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.policy = config.ai_policy
        self.entries: list[AIAuditEntry] = []
        self.egress: list[UngovernedEgressEntry] = []
        self.accepted: dict[AIPurpose, AITagAllowlist] = {
            purpose: "any" if (tags := allowed_tags(self.policy, purpose)) is None else sorted(tags)
            for purpose in AI_PURPOSES
        }

    def _candidate(self, site: str, purpose: AIPurpose, target: _Target) -> AIFallbackAuditEntry:
        destination, provider, tags, host = target
        error = check_tags_allowed(self.policy, purpose=purpose, destination=destination, tags=tags)
        verdict: Literal["BLOCK", "ALLOW"] = "BLOCK" if error else "ALLOW"
        hint = error.hint if error else None
        return AIFallbackAuditEntry(site, destination, provider, _host(host), list(tags), verdict, hint)

    def add(self, site: str, purpose: AIPurpose, target: _Target) -> None:
        primary = self._candidate(site, purpose, target)
        self.entries.append(AIAuditEntry(**vars(primary), purpose=purpose, accepted=self.accepted[purpose]))

    def _model(self, site: str, purpose: AIPurpose, ref: str) -> AIFallbackAuditEntry:
        model = self.config.models[ref]
        settings = model.extra_kwargs or {}
        client = settings.get("client_params") or {}
        keys = ("azure_endpoint", "base_url", "host")
        options = client.get("http_options")
        option_host = options.get("base_url") if isinstance(options, dict) else None
        endpoints = (client.get(key) or settings.get(key) for key in keys)
        host = option_host or next((value for value in endpoints if value), model.host)
        return self._candidate(site, purpose, (f"models.{ref}", model.provider, model.tags, host))

    def _fallbacks(self, site: str, purpose: AIPurpose, ref: str) -> Iterator[AIFallbackAuditEntry]:
        name, level = split_model_reference(ref)
        for fallback in fallback_order(self.config.models, name):
            inherited = f"{fallback}@{level}"
            yield self._model(site, purpose, inherited if level and inherited in self.config.models else fallback)

    def model(self, site: str, purpose: AIPurpose, ref: str | None, *, safeguard: str | None = None) -> None:
        if ref is None or ref not in self.config.models:
            return
        primary = self._model(site, purpose, ref)
        chain = list(self._fallbacks(site, purpose, ref))
        if safeguard is not None:
            fallback_site = f"{site.removesuffix('.model')}.fallback_model"
            fallback = self._model(fallback_site, purpose, safeguard)
            chain.append(fallback)
            if fallback.verdict == "ALLOW":
                chain.extend(self._fallbacks(fallback_site, purpose, safeguard))
        if primary.verdict == "BLOCK":
            fallbacks = tuple(replace(item, verdict="UNREACHED") for item in chain)
        else:
            fallbacks = tuple(replace(item, verdict="EXCLUDED") if item.verdict == "BLOCK" else item for item in chain)
        entry = AIAuditEntry(**vars(primary), purpose=purpose, accepted=self.accepted[purpose], fallbacks=fallbacks)
        self.entries.append(entry)

    def judgment(self, site: str, judgment: JudgmentConfig | None) -> None:
        if isinstance(judgment, LLMJudgmentConfig):
            self.model(site, "judgment", judgment.model)
        elif judgment is not None:
            self.add(site, "judgment", (judgment.provider, judgment.provider, judgment.tags, None))

    def compaction(self, site: str, settings: CompactionConfig, model: str | None = None) -> None:
        if settings.enabled and (settings.model or settings.fallback_model):
            self.model(f"{site}.model", "chat", settings.model or model, safeguard=settings.fallback_model)

    def agents(self) -> None:
        config = self.config
        tools = builtin_tool_registry()
        tool_tags = self.policy.tool_tags if self.policy else {}
        for name, agent in config.agents.items():
            site = f"agents.{name}"
            resolved = config.resolve_agent(name)
            self.model(site, "chat", agent.model)
            self.model(f"{site}.cheap_model", "chat", cheap_model(config, name))
            if agent.compaction is not None or (
                config.defaults.compaction and config.defaults.compaction.model is None
            ):
                self.compaction(f"{site}.compaction", resolved.history_settings.compaction_config, agent.model)
            if agent.skill_learning.enabled:
                self.model(f"{site}.skill_learning.model", "memory", agent.skill_learning.model or agent.model)
            self.agent_judgments(name, site)
            # Resolved authored facts still contain toolkits the policy would remove at runtime.
            for tool in dict.fromkeys((*resolved.tools.tool_names, *resolved.tools.injected)):
                tool_site = f"{site}.tools.{tool}"
                metadata = tools.get(tool)
                if is_ai_service_tool(tool, metadata):
                    self.add(tool_site, "ai_tool", (f"tools.{tool}", tool, tool_tags.get(tool, []), None))
                elif metadata and (
                    metadata.executes_code or metadata.setup_type != SetupType.NONE or tool in _NETWORK_TOOLS
                ):
                    self.egress.append(UngovernedEgressEntry(tool_site, "tool"))

    def agent_judgments(self, name: str, site: str) -> None:
        config = self.config
        if settings := judgments.participation(config, name):
            self.judgment(f"{site}.participation", judgments.participation_judgment(config, settings))
        if mid_turn := judgments.mid_turn(config, name):
            self.judgment(f"{site}.mid_turn", judgments.mid_turn_judgment(config, mid_turn))
        if cold_cache := judgments.cold_cache(config, name):
            self.judgment(f"{site}.cold_cache", judgments.cold_cache_judgment(config, *cold_cache))
        self.judgment(f"{site}.contacts", judgments.contacts_judgment(config, name))

    def memory(self) -> None:
        config, memory = self.config, self.config.memory
        graph = bool(config.knowledge_graph_agents())
        if graph or semantic_embedder_configured(config):
            embed = memory.embedder
            target: _Target = (embed.config.model or embed.provider, embed.provider, embed.tags, embed.config.host)
            self.add("memory.embedder", "embedding", target)
        if memory.backend == "mem0" or any(memory_backend(config, name) == "mem0" for name in config.agents):
            llm = memory.llm
            target = ("ollama/default", "ollama", [], None)
            if llm is not None:
                host = llm.config.get(f"{llm.provider}_base_url")
                if host is None and llm.provider == "ollama":
                    host = llm.config.get("host")
                model = llm.config.get("model")
                label = model if isinstance(model, str) else "default"
                target = (f"{llm.provider}/{label}", llm.provider, llm.tags, host)
            self.add("memory.llm", "memory", target)
        if memory.auto_flush.enabled and config.uses_file_memory():
            self.model("memory.auto_flush.extractor.model", "memory", memory.auto_flush.extractor.model)
        if graph:
            self.model("knowledge_graph.model", "memory", config.knowledge_graph.model)
        for name, base in config.knowledge_bases.items():
            if base.mode == "semantic":
                self.model(f"knowledge_bases.{name}.chunk_context_model", "memory", base.chunk_context_model)
        if rerank := config.reranker:
            name, host = (
                (rerank.model, rerank.url) if isinstance(rerank, KnowledgeRerankerConfig) else (rerank.provider, None)
            )
            target = (name, rerank.provider, rerank.tags, host)
            self.add("reranker", "rerank", target)

    def voice(self) -> None:
        voice, calls = self.config.voice, self.config.calls
        if voice.enabled or voice.dictation_enabled or calls.transcripts.enabled:
            stt = voice.stt
            self.add("voice.stt", "speech", (stt.model, stt.provider, stt.tags, stt.host))
        if voice.enabled:
            self.model("voice.intelligence.model", "speech", voice.intelligence.model)
        if calls.transcripts.enabled:
            self.model("calls.transcripts.notes_model", "summary", calls.transcripts.notes_model)
        profiles = (
            {name: calls.resolve_agent_config(agent) for agent, name in calls.agents.items()} if calls.enabled else {}
        )
        for name, profile in profiles.items():
            site = f"calls.profiles.{name}"
            if profile.backend == "cascaded":
                for field, service in (("stt", profile.stt), ("tts", profile.tts)):
                    self.add(f"{site}.{field}", "speech", (service.model, service.provider, service.tags, service.host))
                self.model(f"{site}.model", "chat", profile.model)
            else:
                self.add(site, "speech", (profile.model, "openai", profile.tags, None))
                if profile.backend == "live":
                    self.model(f"{site}.agent_model", "chat", profile.agent_model)

    def report(self) -> AIPolicyAuditReport:
        config, policy = self.config, self.policy
        allowlists = (policy.default, *policy.purposes.values()) if policy else ()
        referenced = {tag for tags in allowlists if tags != "any" for tag in tags}
        configured = {tag for entry in self.entries for tag in entry.tags}
        for destination in (
            *config.models.values(),
            *config.judgments.values(),
            *config.calls.profiles.values(),
            config.memory.embedder,
            config.memory.llm,
            config.reranker,
            config.voice.stt,
        ):
            if isinstance(destination, CascadedCallProfile):
                configured.update(destination.stt.tags, destination.tts.tags)
            elif destination is not None and not isinstance(destination, LLMJudgmentConfig):
                configured.update(destination.tags)
        if policy:
            configured.update(
                tag for tool, tags in policy.tool_tags.items() if is_ai_service_tool(tool) for tag in tags
            )
        by_tag = {
            tag: [p for p, tags in self.accepted.items() if tags == "any" or tag in tags]
            for tag in sorted(configured | referenced)
        }
        return AIPolicyAuditReport(
            policy is not None,
            self.accepted,
            by_tag,
            tuple(sorted(referenced - configured)),
            tuple(sorted(configured - referenced)) if policy else (),
            tuple(self.entries),
            tuple(self.egress),
        )


def audit_ai_policy(config: Config) -> AIPolicyAuditReport:
    """Describe where a configuration can send AI requests, including with no policy enabled."""
    audit = _Inventory(config)
    audit.agents()
    sections: tuple[tuple[str, AIPurpose, dict[str, str]], ...] = (
        ("teams", "chat", {name: team.model for name, team in config.teams.items()}),
        ("room_models", "chat", config.room_models),
        ("room_thread_summary_models", "summary", config.room_thread_summary_models),
    )
    for section, purpose, references in sections:
        for name, ref in references.items():
            audit.model(f"{section}.{name}", purpose, ref)
    if config.agents or config.teams:
        audit.model("router.model", "routing", config.router.model)
        audit.judgment("router.judgment", judgments.router_judgment(config))
    for name, judge in config.judgments.items():
        audit.judgment(f"judgments.{name}", judge)
    if config.budgets is not None:
        audit.model("budgets.fallback_model", "chat", config.budgets.fallback_model)
    audit.model("defaults.thread_summary_model", "summary", config.defaults.thread_summary_model)
    if config.defaults.compaction is not None:
        audit.compaction("defaults.compaction", config.defaults.compaction)
    audit.memory()
    audit.voice()
    audit.egress.extend(
        UngovernedEgressEntry(f"mcp_servers.{name}", "MCP server")
        for name, mcp in config.mcp_servers.items()
        if mcp.enabled
    )
    audit.egress.extend(
        UngovernedEgressEntry(f"plugins[{index}]", "plugin")
        for index, plugin in enumerate(config.plugins)
        if plugin.enabled
    )
    return audit.report()
